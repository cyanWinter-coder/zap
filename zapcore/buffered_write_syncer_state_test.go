// Copyright (c) 2026 Uber Technologies, Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

package zapcore

import (
	"bytes"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/internal/ztest"
)

// controllableSink is a WriteSyncer whose Write/Sync behavior can be toggled
// from a test: failures, short writes, and call counts are all observable.
type controllableSink struct {
	mu sync.Mutex

	buf      bytes.Buffer
	writeErr error
	syncErr  error
	shortBy  int // number of trailing bytes to refuse on each Write
	// acceptN, when non-negative, caps how many bytes each Write accepts.
	// Used together with writeErr to model a genuine partial sink failure.
	acceptN  int
	writeCnt int
	syncCnt  int
}

func (c *controllableSink) Write(p []byte) (int, error) {
	c.mu.Lock()
	defer c.mu.Unlock()

	c.writeCnt++
	n := len(p) - c.shortBy
	if c.acceptN >= 0 && n > c.acceptN {
		n = c.acceptN
	}
	if n > 0 {
		c.buf.Write(p[:n])
	}
	return n, c.writeErr
}

func (c *controllableSink) Sync() error {
	c.mu.Lock()
	defer c.mu.Unlock()

	c.syncCnt++
	return c.syncErr
}

func (c *controllableSink) snapshot() string {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.buf.String()
}

func (c *controllableSink) counts() (writes, syncs int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.writeCnt, c.syncCnt
}

func (c *controllableSink) setWriteErr(err error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.writeErr = err
}

// Requirement 3: a partial sink failure on flush returns a recoverable error,
// aborts the later Sync step, and retains the uncommitted data.
func TestBufferedWriteSyncerRecoverableFlushError(t *testing.T) {
	sink := &controllableSink{writeErr: errors.New("disk on fire"), acceptN: 3}
	ws := &BufferedWriteSyncer{WS: sink, Size: 64}

	_, err := ws.Write([]byte("hello"))
	require.NoError(t, err)

	err = ws.Sync()
	require.Error(t, err)
	assert.True(t, IsRecoverable(err), "expected a RecoverableError, got %v", err)

	// The Sync step must not run after the failed write step.
	_, syncs := sink.counts()
	assert.Zero(t, syncs, "Sync must not run after a partial write failure")

	// The unaccepted bytes must remain buffered so the request can be retried.
	ws.mu.Lock()
	assert.Equal(t, "lo", string(ws.journal.buf), "uncommitted data must be retained")
	ws.mu.Unlock()

	// Once the sink recovers, retrying Sync commits the retained data.
	sink.setWriteErr(nil)
	sink.acceptN = -1
	require.NoError(t, ws.Sync())
	assert.Equal(t, "hello", sink.snapshot())
	require.NoError(t, ws.Stop())
}

// Requirement 3: a short write without an error is still a recoverable
// failure, and only the accepted bytes leave the buffer.
func TestBufferedWriteSyncerShortWriteIsRecoverable(t *testing.T) {
	sink := &controllableSink{shortBy: 2, acceptN: -1}
	ws := &BufferedWriteSyncer{WS: sink, Size: 64}

	_, err := ws.Write([]byte("hello"))
	require.NoError(t, err)

	err = ws.Sync()
	require.Error(t, err)
	assert.True(t, IsRecoverable(err))
	assert.Equal(t, "hel", sink.snapshot(), "only accepted bytes should reach the sink")

	ws.mu.Lock()
	assert.Equal(t, "lo", string(ws.journal.buf), "refused bytes must stay buffered")
	ws.mu.Unlock()

	// The remainder is retried on every later attempt until it commits;
	// Stop performs the final retry and only succeeds once the sink accepts.
	sink.shortBy = 0
	require.NoError(t, ws.Stop())
	assert.Equal(t, "hello", sink.snapshot())
}

// Requirement 4: replaying the same request reuses the committed result and
// never touches the sink twice; a failed drain is retried (not replayed) while
// data remains buffered, whereas a full-accept failure is delivered once.
func TestBufferedWriteSyncerReplayReusesResult(t *testing.T) {
	sink := &controllableSink{acceptN: -1}
	ws := &BufferedWriteSyncer{WS: sink, Size: 64}

	_, err := ws.Write([]byte("abc"))
	require.NoError(t, err)

	// First sync drains the buffer and syncs the sink.
	require.NoError(t, ws.Sync())
	writes, syncs := sink.counts()
	assert.Equal(t, 1, writes)
	assert.Equal(t, 1, syncs)

	// An identical request (no state change) must replay the drain instead of
	// writing the data again, while Sync still runs because callers asked for
	// it explicitly.
	require.NoError(t, ws.Sync())
	writes, syncs = sink.counts()
	assert.Equal(t, 1, writes, "replay must not issue a second Write")
	assert.Equal(t, 2, syncs, "explicit Sync must still run")
	assert.Equal(t, "abc", sink.snapshot())
	require.NoError(t, ws.Stop())

	// A drain that fails while data stays buffered is retried on every
	// attempt: the failure is not a committed result and must not be replayed.
	partial := &controllableSink{writeErr: errors.New("nope"), acceptN: 1}
	pws := &BufferedWriteSyncer{WS: partial, Size: 64}
	_, err = pws.Write([]byte("xyz"))
	require.NoError(t, err)

	err = pws.Sync()
	require.Error(t, err)
	assert.True(t, IsRecoverable(err))
	errAgain := pws.Sync()
	require.Error(t, errAgain, "retained data must be retried")
	writes, _ = partial.counts()
	assert.Equal(t, 2, writes, "pending data must be retried against the sink")
	require.Error(t, pws.Stop())

	// A full-accept drain failure has nothing left to retry, so its error is
	// held in the journal and delivered exactly once on the next attempt; the
	// attempt after that replays the clean committed state. The sink's Sync
	// itself stays healthy so only the drain error is tested.
	failing := &controllableSink{writeErr: errors.New("nope"), acceptN: -1}
	fws := &BufferedWriteSyncer{WS: failing, Size: 64}
	_, err = fws.Write([]byte("xyz"))
	require.NoError(t, err)

	err = fws.Sync()
	require.Error(t, err)
	assert.True(t, IsRecoverable(err))

	// Clear the drain failure before the retry: the buffer is already empty,
	// so no new Write happens. The next attempt delivers the recorded error
	// one last time, and the one after that replays without touching the sink.
	failing.setWriteErr(nil)
	err = fws.Sync()
	require.Error(t, err, "recorded full-accept error is delivered once")
	assert.True(t, IsRecoverable(err))
	require.NoError(t, fws.Sync(), "journal must be clean after the one-shot delivery")
	writes, _ = failing.counts()
	assert.Equal(t, 1, writes, "replay must not issue a second Write")
	require.NoError(t, fws.Stop())

	// Stop surfaces the same recoverable error once; subsequent Stop calls
	// are idempotent no-ops.
	stopping := &controllableSink{writeErr: errors.New("nope"), acceptN: -1}
	sws := &BufferedWriteSyncer{WS: stopping, Size: 64}
	_, err = sws.Write([]byte("xyz"))
	require.NoError(t, err)
	err = sws.Stop()
	require.Error(t, err)
	assert.True(t, IsRecoverable(err))
	require.NoError(t, sws.Stop())
}

// Requirement 4: flush ticks that land after Stop are stale and must be
// ignored rather than committing data through a retired loop.
func TestBufferedWriteSyncerStaleTickIgnored(t *testing.T) {
	clock := ztest.NewMockClock()
	sink := &controllableSink{acceptN: -1}
	ws := &BufferedWriteSyncer{
		WS:            sink,
		Size:          64,
		FlushInterval: time.Microsecond,
		Clock:         clock,
	}

	_, err := ws.Write([]byte("tick"))
	require.NoError(t, err)

	// Advance time to let a tick commit, then stop. The epoch must move so any
	// tick already queued by the mock clock is treated as stale.
	clock.Add(10 * time.Microsecond)
	assert.Equal(t, "tick", sink.snapshot())
	require.NoError(t, ws.Stop())

	ws.mu.Lock()
	stoppedEpoch := ws.epoch
	ws.mu.Unlock()

	// Driving the clock by one more interval must not restart any work or
	// mutate state: ticks scheduled after Stop belong to the retired epoch.
	clock.Add(10 * time.Microsecond)
	ws.mu.Lock()
	assert.True(t, ws.stopped)
	assert.Equal(t, stoppedEpoch, ws.epoch)
	ws.mu.Unlock()
}

// Requirement 5: once the close entry is shut, new writes are rejected; Stop
// waits for in-flight work and is idempotent.
func TestBufferedWriteSyncerStopRejectsWritesAndIsIdempotent(t *testing.T) {
	sink := &controllableSink{acceptN: -1}
	ws := &BufferedWriteSyncer{WS: sink, Size: 64}

	_, err := ws.Write([]byte("first"))
	require.NoError(t, err)

	require.NoError(t, ws.Stop())
	assert.Equal(t, "first", sink.snapshot())

	// Writes after close fail with a non-recoverable sentinel.
	n, err := ws.Write([]byte("second"))
	assert.Equal(t, 0, n)
	require.ErrorIs(t, err, ErrFlusherStopped)
	assert.False(t, IsRecoverable(err))

	// Repeated Stop is a no-op and never re-reports an error.
	require.NoError(t, ws.Stop())
	require.NoError(t, ws.Stop())
}

// Requirement 5: a failed Stop leaves data recoverable; Stop itself stays
// idempotent afterwards, and a later Sync retries the retained commit once the
// sink recovers.
func TestBufferedWriteSyncerStopFailureIsRecoverable(t *testing.T) {
	sink := &controllableSink{writeErr: errors.New("ebusy"), acceptN: 4}
	ws := &BufferedWriteSyncer{WS: sink, Size: 64}

	_, err := ws.Write([]byte("retained"))
	require.NoError(t, err)

	err = ws.Stop()
	require.Error(t, err)
	assert.True(t, IsRecoverable(err), "Stop must surface a recoverable error, got %v", err)

	// The uncommitted remainder is still owned by the journal after a failed Stop.
	ws.mu.Lock()
	assert.Equal(t, "ined", string(ws.journal.buf))
	ws.mu.Unlock()

	// Repeated Stop is idempotent: it never re-runs shutdown or re-reports.
	require.NoError(t, ws.Stop())
	require.NoError(t, ws.Stop())

	// New writes remain rejected; only an explicit Sync retries the commit.
	_, err = ws.Write([]byte("nope"))
	require.ErrorIs(t, err, ErrFlusherStopped)

	sink.setWriteErr(nil)
	sink.acceptN = -1
	require.NoError(t, ws.Sync())
	assert.Equal(t, "retained", sink.snapshot())
}

// Requirement 5: concurrent writes racing with Stop all settle--either they
// were committed before the gate closed or they receive ErrFlusherStopped--and
// the flush loop goroutine is always reaped.
func TestBufferedWriteSyncerConcurrentStop(t *testing.T) {
	sink := &controllableSink{acceptN: -1}
	ws := &BufferedWriteSyncer{WS: sink, Size: 8}

	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 200; j++ {
				if _, err := ws.Write([]byte("log line\n")); err != nil {
					if !errors.Is(err, ErrFlusherStopped) {
						assert.True(t, IsRecoverable(err), "unexpected error %v", err)
					}
					return
				}
			}
		}()
	}

	// Give writers a head start, then close while some are still in flight.
	time.Sleep(5 * time.Millisecond)
	require.NoError(t, ws.Stop())
	wg.Wait()

	// No goroutine should remain after Stop (also enforced by goleak).
	ws.mu.Lock()
	assert.True(t, ws.stopped)
	select {
	case <-ws.done:
	default:
		t.Fatal("flush loop did not finish before Stop returned")
	}
	ws.mu.Unlock()
}

// Requirement 2: a tee of cores sharing one BufferedWriteSyncer reads the same
// journal; commits made through one core are visible (and replayed) through the
// other, with no duplicate sink writes.
func TestBufferedWriteSyncerTeeSharesJournal(t *testing.T) {
	sink := &controllableSink{acceptN: -1}
	bws := &BufferedWriteSyncer{WS: sink, Size: 4096}
	defer func() { assert.NoError(t, bws.Stop()) }()

	encCfg := EncoderConfig{
		TimeKey:        "ts",
		LevelKey:       "level",
		NameKey:        "logger",
		MessageKey:     "msg",
		EncodeTime:     ISO8601TimeEncoder,
		EncodeLevel:    LowercaseLevelEncoder,
		EncodeDuration: SecondsDurationEncoder,
	}
	enc := NewJSONEncoder(encCfg)
	coreA := NewCore(enc, bws, DebugLevel)
	coreB := NewCore(enc.Clone(), bws, DebugLevel)
	tee := NewTee(coreA, coreB)

	entry := Entry{Level: InfoLevel, Message: "shared", Time: time.Now()}
	require.NoError(t, tee.Write(entry, nil))

	// Both cores wrote into the single shared journal.
	bws.mu.Lock()
	pending := string(bws.journal.buf)
	bws.mu.Unlock()
	assert.Contains(t, pending, "shared")
	require.NotEmpty(t, pending)

	// One Sync drains both cores' data through the single commit point.
	require.NoError(t, tee.Sync())
	writes, syncs := sink.counts()
	assert.Equal(t, 1, writes, "tee must not double-commit the shared journal")
	assert.GreaterOrEqual(t, syncs, 1)
}

// Requirement 1/6: a write larger than the buffer bypasses it and reaches the
// sink directly, preserving the bufio-compatible large-write path. Its error
// is returned to the Write caller and, matching historical behavior, is not
// retained for a later Sync.
func TestBufferedWriteSyncerOversizedDirectWrite(t *testing.T) {
	sink := &controllableSink{acceptN: -1}
	ws := &BufferedWriteSyncer{WS: sink, Size: 4}

	big := []byte("this payload is much larger than the buffer")
	n, err := ws.Write(big)
	require.NoError(t, err)
	assert.Equal(t, len(big), n)
	assert.Equal(t, string(big), sink.snapshot(), "oversized write must reach the sink directly")

	// Nothing stays buffered after a direct write.
	ws.mu.Lock()
	assert.Empty(t, ws.journal.buf)
	assert.Equal(t, ws.journal.committedSeq, ws.journal.dirtySeq)
	ws.mu.Unlock()
	require.NoError(t, ws.Stop())

	// A failing direct write reports the error to Write only; a subsequent
	// Sync still succeeds because the error was never journalized.
	failing := &controllableSink{writeErr: errors.New("pipe gone"), acceptN: -1}
	fws := &BufferedWriteSyncer{WS: failing, Size: 4}
	_, err = fws.Write(big)
	require.Error(t, err)
	require.NoError(t, fws.Sync())
	require.NoError(t, fws.Stop())
}

// Requirement 1/6: a periodic tick performs a full commit--drain plus sink
// Sync--matching the historical Sync() driven flush loop.
func TestBufferedWriteSyncerTickSyncsSink(t *testing.T) {
	clock := ztest.NewMockClock()
	sink := &controllableSink{acceptN: -1}
	ws := &BufferedWriteSyncer{
		WS:            sink,
		Size:          64,
		FlushInterval: time.Microsecond,
		Clock:         clock,
	}

	_, err := ws.Write([]byte("periodic"))
	require.NoError(t, err)

	_, syncsBefore := sink.counts()
	clock.Add(10 * time.Microsecond)

	assert.Equal(t, "periodic", sink.snapshot())
	_, syncsAfter := sink.counts()
	assert.Greater(t, syncsAfter, syncsBefore, "a tick must sync the underlying sink")
	require.NoError(t, ws.Stop())
}
