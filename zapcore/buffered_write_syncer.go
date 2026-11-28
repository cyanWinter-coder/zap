// Copyright (c) 2021 Uber Technologies, Inc.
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
	"errors"
	"io"
	"sync"
	"time"
)

const (
	// _defaultBufferSize specifies the default size used by Buffer.
	_defaultBufferSize = 256 * 1024 // 256 kB

	// _defaultFlushInterval specifies the default flush interval for
	// Buffer.
	_defaultFlushInterval = 30 * time.Second
)

// ErrFlusherStopped is returned when a write is attempted on a
// BufferedWriteSyncer that has already been stopped via Stop.
//
// The error is not recoverable: a BufferedWriteSyncer cannot be restarted.
var ErrFlusherStopped = errors.New("buffered write syncer is already stopped")

// RecoverableError marks an error that the caller may safely resolve by
// retrying the failed operation later.
//
// A BufferedWriteSyncer returns a RecoverableError when a partial sink
// failure leaves data uncommitted. The buffered data is retained, so a
// subsequent Sync or Stop can retry the commit once the underlying
// WriteSyncer recovers.
type RecoverableError interface {
	error

	// Recoverable reports whether the failed operation may be retried.
	Recoverable() bool
}

// IsRecoverable reports whether err (or any error in its chain) is a
// [RecoverableError] whose Recoverable method returns true.
func IsRecoverable(err error) bool {
	var r RecoverableError
	if errors.As(err, &r) {
		return r.Recoverable()
	}
	return false
}

// recoverableFlushError wraps an error observed while committing buffered
// data to the underlying sink. It signals that uncommitted data was retained
// and the commit can be retried.
type recoverableFlushError struct {
	err error
}

func (e *recoverableFlushError) Error() string {
	return "recoverable flush failure: " + e.err.Error()
}

func (e *recoverableFlushError) Unwrap() error { return e.err }

func (e *recoverableFlushError) Recoverable() bool { return true }

// flushJournal is the single source of truth for the state of data moving
// through a BufferedWriteSyncer. Both the foreground Write/Sync/Stop calls
// and the background flush loop read and update this journal; neither keeps
// any side state of its own about what has or has not been committed.
//
// Every method assumes the caller holds the owning BufferedWriteSyncer's
// mutex.
type flushJournal struct {
	// buf holds data accepted by Write but not yet committed to the
	// underlying sink.
	buf []byte

	// dirtySeq increments on every state change (an accepted write).
	dirtySeq uint64

	// committedSeq is dirtySeq at the time of the most recent successful
	// full drain of buf into the sink.
	committedSeq uint64

	// pendingErr holds the error of a drain that the sink accepted in full
	// but still reported as failed. With nothing left buffered, the error is
	// delivered exactly once to the next commit attempt and then cleared,
	// mirroring the stored FlushError of a bufio.Writer as an explicit,
	// journal-owned record instead of hidden writer state.
	pendingErr error
}

// pending reports whether there is data buffered ahead of the committed
// point.
func (j *flushJournal) pending() bool {
	return len(j.buf) > 0
}

// append accepts data into the buffer and records the state change. A new
// state change supersedes any error waiting to be delivered.
func (j *flushJournal) append(bs []byte) {
	j.buf = append(j.buf, bs...)
	j.dirtySeq++
	j.pendingErr = nil
}

// takePendingErr delivers and clears the one-shot error of a drain that
// emptied the buffer. It returns nil when no such error is recorded.
func (j *flushJournal) takePendingErr() error {
	err := j.pendingErr
	j.pendingErr = nil
	return err
}

// A BufferedWriteSyncer is a WriteSyncer that buffers writes in-memory before
// flushing them to a wrapped WriteSyncer after reaching some limit, or at some
// fixed interval--whichever comes first.
//
// BufferedWriteSyncer is safe for concurrent use. You don't need to use
// zapcore.Lock for WriteSyncers with BufferedWriteSyncer.
//
// To set up a BufferedWriteSyncer, construct a WriteSyncer for your log
// destination (*os.File is a valid WriteSyncer), wrap it with
// BufferedWriteSyncer, and defer a Stop() call for when you no longer need the
// object.
//
//	 func main() {
//	   ws := ... // your log destination
//	   bws := &zapcore.BufferedWriteSyncer{WS: ws}
//	   defer bws.Stop()
//
//	   // ...
//	   core := zapcore.NewCore(enc, bws, lvl)
//	   logger := zap.New(core)
//
//	   // ...
//	}
//
// By default, a BufferedWriteSyncer will buffer up to 256 kilobytes of logs,
// waiting at most 30 seconds between flushes.
// You can customize these parameters by setting the Size or FlushInterval
// fields.
// For example, the following buffers up to 512 kB of logs before flushing them
// to Stderr, with a maximum of one minute between each flush.
//
//	ws := &BufferedWriteSyncer{
//	  WS:            os.Stderr,
//	  Size:          512 * 1024, // 512 kB
//	  FlushInterval: time.Minute,
//	}
//	defer ws.Stop()
type BufferedWriteSyncer struct {
	// WS is the WriteSyncer around which BufferedWriteSyncer will buffer
	// writes.
	//
	// This field is required.
	WS WriteSyncer

	// Size specifies the maximum amount of data the writer will buffered
	// before flushing.
	//
	// Defaults to 256 kB if unspecified.
	Size int

	// FlushInterval specifies how often the writer should flush data if
	// there have been no writes.
	//
	// Defaults to 30 seconds if unspecified.
	FlushInterval time.Duration

	// Clock, if specified, provides control of the source of time for the
	// writer.
	//
	// Defaults to the system clock.
	Clock Clock

	// unexported fields for state
	mu      sync.Mutex
	stopped bool // whether Stop() has run

	// journal is the only place commit state lives. The background flush
	// loop and every foreground method coordinate through it; neither side
	// keeps a separate view of what has been flushed.
	journal flushJournal

	ticker *time.Ticker
	stop   chan struct{} // closed when flushLoop should stop
	done   chan struct{} // closed when flushLoop has stopped

	// epoch identifies the flush loop generation that owns ticker. It moves
	// forward when the loop is retired, so a tick delivered during shutdown
	// is recognized as a stale callback and ignored.
	epoch uint64
}

func (s *BufferedWriteSyncer) initialize() {
	size := s.Size
	if size == 0 {
		size = _defaultBufferSize
	}

	flushInterval := s.FlushInterval
	if flushInterval == 0 {
		flushInterval = _defaultFlushInterval
	}

	if s.Clock == nil {
		s.Clock = DefaultClock
	}

	if cap(s.journal.buf) == 0 {
		s.journal.buf = make([]byte, 0, size)
	}
	s.ticker = s.Clock.NewTicker(flushInterval)
	s.stop = make(chan struct{})
	s.done = make(chan struct{})
	go s.flushLoop(s.epoch, s.stop, s.done)
}

// Write writes log data into buffer syncer directly, multiple Write calls will be batched,
// and log data will be flushed to disk when the buffer is full or periodically.
func (s *BufferedWriteSyncer) Write(bs []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.stopped {
		return 0, ErrFlusherStopped
	}

	if !s.active() {
		s.initialize()
	}

	// A write larger than the buffer cannot be batched: commit whatever is
	// buffered first, then send it straight to the sink. This mirrors
	// bufio.Writer, which never splits a large write across the buffer when
	// the buffer is empty. Its outcome is returned to this caller directly
	// and is not retained, matching the historical behavior.
	if len(bs) > cap(s.journal.buf) {
		if err := s.commitLocked(false); err != nil {
			return 0, err
		}
		return s.WS.Write(bs)
	}

	// Commit the pending batch first when the new data does not fit, so a
	// sink failure can never split a single Write across a flush boundary.
	if len(bs) > cap(s.journal.buf)-len(s.journal.buf) && s.journal.pending() {
		if err := s.commitLocked(false); err != nil {
			return 0, err
		}
	}

	s.journal.append(bs)
	return len(bs), nil
}

// Sync flushes buffered log data into disk directly.
func (s *BufferedWriteSyncer) Sync() error {
	s.mu.Lock()
	defer s.mu.Unlock()

	if !s.active() {
		// Never initialized (or already stopped without ever starting):
		// nothing is buffered, but keep the historical behavior of still
		// syncing the wrapped sink.
		if s.stop == nil {
			return s.WS.Sync()
		}
		// Stopped after running: retry the final commit so a caller can
		// recover from a partial sink failure reported by Stop.
		return s.commitLocked(true)
	}

	return s.commitLocked(true)
}

// active reports whether the background flush loop is running.
func (s *BufferedWriteSyncer) active() bool {
	return s.stop != nil && !s.stopped
}

// commitLocked is the single commit point for the whole syncer. It drains the
// journal buffer into the wrapped sink and, when doSync is set, follows with
// a sink Sync. A partial sink failure aborts every later step and is returned
// as a RecoverableError; the uncommitted data stays in the journal so the
// request can be retried after a new write or once the sink recovers.
//
// The caller must hold s.mu.
func (s *BufferedWriteSyncer) commitLocked(doSync bool) error {
	j := &s.journal

	// Step 1: drain the buffer into the sink.
	switch {
	case j.pending():
		// Uncommitted data is present, so this attempt always reaches the
		// sink: a failure is not a committed result and cannot be replayed.
		origLen := len(j.buf)
		n, err := s.WS.Write(j.buf)
		if n > 0 {
			// Drop only the bytes the sink actually accepted; the rest stays
			// buffered for a retry.
			remaining := copy(j.buf, j.buf[n:])
			j.buf = j.buf[:remaining]
		}
		if err != nil {
			err = &recoverableFlushError{err: err}
			if !j.pending() {
				// The sink accepted the full batch but still failed: the data
				// is committed as far as the buffer is concerned, so advance
				// the commit point and hold the error for a one-shot delivery
				// instead of dropping it on the floor or retrying a duplicate
				// write.
				j.committedSeq = j.dirtySeq
				j.pendingErr = err
			}
			return err
		}
		if n < origLen {
			// A short write without an error still leaves data behind.
			return &recoverableFlushError{err: io.ErrShortWrite}
		}
		j.committedSeq = j.dirtySeq

	case j.committedSeq == j.dirtySeq && j.pendingErr == nil:
		// This exact state is already fully committed: replay it by skipping
		// the sink Write. Explicit Sync still runs in step 2.

	default:
		// The buffer is empty but a previous full-accept drain failed. Deliver
		// that recorded result once; the following identical request replays
		// the now-clean committed state.
		if err := j.takePendingErr(); err != nil {
			return err
		}
	}

	if !doSync {
		return nil
	}

	// Step 2: sync the sink. This always runs for Sync/Stop, even when the
	// drain was replayed, because a previous tick may have written the data
	// without ever syncing it.
	if err := s.WS.Sync(); err != nil {
		err = &recoverableFlushError{err: err}
		return err
	}
	return nil
}

// flushLoop flushes the buffer at the configured interval until Stop is
// called. It holds no state of its own: every tick simply asks the journal to
// commit, and ticks retired alongside an old loop are ignored as stale.
func (s *BufferedWriteSyncer) flushLoop(epoch uint64, stop, done chan struct{}) {
	defer close(done)

	for {
		select {
		case <-s.ticker.C:
			// Errors are intentionally discarded: they are recorded in the
			// journal and returned to the next Sync/Stop caller, which is the
			// only authoritative read of the commit result.
			_ = s.timedFlush(epoch)
		case <-stop:
			return
		}
	}
}

func (s *BufferedWriteSyncer) timedFlush(epoch uint64) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	// Stale callback from a ticker whose loop was retired, or a tick that
	// landed while Stop was shutting down: ignore it.
	if s.stopped || s.epoch != epoch {
		return nil
	}
	// A tick is a full periodic commit: drain the buffer and sync the sink,
	// matching the historical Sync() driven flush loop.
	return s.commitLocked(true)
}

// Stop closes the buffer, cleans up background goroutines, and flushes
// remaining unwritten data.
//
// Stop is idempotent: only the first call performs shutdown work and returns
// its result; subsequent calls return nil. If the final commit fails with a
// partial sink failure, a RecoverableError is returned and the uncommitted
// data is retained for a later Sync retry.
func (s *BufferedWriteSyncer) Stop() (err error) {
	// Critical section: reject new work and retire the flush loop. This is
	// the only place the stopped flag transitions.
	started := func() bool {
		s.mu.Lock()
		defer s.mu.Unlock()

		if s.stopped {
			return false
		}
		s.stopped = true

		if s.stop == nil {
			// Never initialized: nothing is running or buffered. Marking
			// stopped is enough, and a later Write must fail.
			return false
		}

		s.epoch++
		if s.ticker != nil {
			s.ticker.Stop()
		}
		close(s.stop) // tell flushLoop to stop
		return true
	}()

	// Already stopped, or never initialized: shutdown is complete and
	// idempotent.
	if !started {
		return nil
	}

	// Wait for the flush loop to end outside of the lock, as it may need the
	// lock to complete. See https://github.com/uber-go/zap/issues/1428.
	<-s.done

	s.mu.Lock()
	defer s.mu.Unlock()

	// Final commit. On a partial sink failure this returns a
	// RecoverableError and performs no further steps; the data stays in the
	// journal and Sync can still be called to retry.
	return s.commitLocked(true)
}
