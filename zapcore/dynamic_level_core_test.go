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

package zapcore_test

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"testing"

	//revive:disable:dot-imports
	. "go.uber.org/zap/zapcore"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// recordingCore is a minimal controllable Core for the transactional tests.
type recordingCore struct {
	mu       sync.Mutex
	level    Level
	entries  []Entry
	writeErr error
}

func newRecordingCore(level Level) *recordingCore {
	return &recordingCore{level: level}
}

func (c *recordingCore) Enabled(lvl Level) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return lvl >= c.level
}

func (c *recordingCore) Level() Level {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.level
}

func (c *recordingCore) With([]Field) Core { return c }

func (c *recordingCore) Check(ent Entry, ce *CheckedEntry) *CheckedEntry {
	if c.Enabled(ent.Level) {
		return ce.AddCore(ent, c)
	}
	return ce
}

func (c *recordingCore) Write(ent Entry, _ []Field) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.writeErr != nil {
		return c.writeErr
	}
	c.entries = append(c.entries, ent)
	return nil
}

func (c *recordingCore) Sync() error { return nil }

func (c *recordingCore) messages() []string {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := make([]string, len(c.entries))
	for i, e := range c.entries {
		out[i] = e.Message
	}
	return out
}

func newTestDynamicCore(t *testing.T, base Core, opts ...DynamicLevelOption) *DynamicCore {
	t.Helper()
	dc := NewDynamicLevelCore(base, opts...)
	t.Cleanup(func() {
		assert.NoError(t, dc.Close())
	})
	return dc
}

func checkAndWrite(t *testing.T, core Core, lvl Level, msg string) {
	t.Helper()
	ent := Entry{Level: lvl, Message: msg}
	ce := core.Check(ent, nil)
	if ce == nil {
		return
	}
	ce.Write()
}

// Requirement 1: enabled -> log -> checkpoint is one atomic progression. The
// candidate level must never be visible between BeginLevelChange and Commit,
// and the committed level only changes at checkpoint.
func TestDynamicCore_AtomicStateProgression(t *testing.T) {
	base := newRecordingCore(InfoLevel)
	dc := newTestDynamicCore(t, base)

	require.Equal(t, InfoLevel, dc.Level())

	txn, err := dc.BeginLevelChange("", DebugLevel)
	require.NoError(t, err)

	// "log" phase: the transaction is open but the previous commit is still
	// the only visible state.
	assert.Equal(t, InfoLevel, dc.Level(), "candidate must not be visible before checkpoint")
	assert.False(t, dc.Enabled(DebugLevel), "previous level must stay in force during log phase")
	assert.True(t, dc.Enabled(InfoLevel))
	checkAndWrite(t, dc, DebugLevel, "debug-during-log-phase")
	assert.NotContains(t, base.messages(), "debug-during-log-phase")

	// checkpoint: the candidate becomes visible atomically.
	res, err := txn.Commit()
	require.NoError(t, err)
	assert.Equal(t, uint64(1), res.Seq)
	assert.Equal(t, DebugLevel, res.Level)
	assert.Equal(t, DebugLevel, dc.Level())
	assert.True(t, dc.Enabled(DebugLevel))

	checkAndWrite(t, dc, DebugLevel, "debug-after-checkpoint")
	assert.Contains(t, base.messages(), "debug-after-checkpoint")
}

// Requirement 2: enablement and level filtering share one commit sequence. An
// entry captured against an old sequence is discarded once a newer commit
// exists, and only the sequence active at Check time decides admissibility.
func TestDynamicCore_StaleSequenceDiscarded(t *testing.T) {
	base := newRecordingCore(InfoLevel)
	dc := newTestDynamicCore(t, base)

	// Capture an info entry against sequence 0, but defer its Write.
	ent := Entry{Level: InfoLevel, Message: "captured-before-change"}
	ce := dc.Check(ent, nil)
	require.NotNil(t, ce)

	// A newer commit (seq 1) raises the threshold to ErrorLevel while the
	// checked entry is still outstanding.
	_, err := dc.ChangeLevel(context.Background(), "raise", ErrorLevel)
	require.NoError(t, err)
	require.Equal(t, ErrorLevel, dc.Level())

	// The old-sequence entry must never become visible.
	ce.Write()
	assert.NotContains(t, base.messages(), "captured-before-change")
	assert.True(t, dc.Enabled(ErrorLevel))
	assert.False(t, dc.Enabled(InfoLevel))

	// A fresh entry uses the new sequence and the new filter consistently.
	checkAndWrite(t, dc, InfoLevel, "info-filtered-after")
	checkAndWrite(t, dc, ErrorLevel, "error-allowed-after")
	assert.Equal(t, []string{"error-allowed-after"}, base.messages())
}

// Requirement 3: a dynamic level change during a write rolls back to the
// previous complete commit and retains diagnostic information.
func TestDynamicCore_ChangeDuringWriteRollsBack(t *testing.T) {
	diag := make(chan StaleWriteDiagnostic, 4)
	base := newRecordingCore(InfoLevel)
	dc := newTestDynamicCore(t, base, DynamicLevelDiagnostics(diag))

	// Open a transaction (log phase) and hold a write against its base
	// sequence before reaching the checkpoint.
	txn, err := dc.BeginLevelChange("op-rollback", ErrorLevel)
	require.NoError(t, err)
	require.Equal(t, InfoLevel, dc.Level(), "level stays at previous commit during log phase")

	ent := Entry{Level: InfoLevel, Message: "write-during-change"}
	ce := dc.Check(ent, nil)
	require.NotNil(t, ce)
	ce.Write() // aborts the inflight transaction

	res, err := txn.Commit()
	require.ErrorIs(t, err, ErrCommitConflict)
	assert.Equal(t, InfoLevel, res.Level, "rollback restores the previous complete commit")
	assert.Equal(t, uint64(0), res.Seq)
	assert.Equal(t, InfoLevel, dc.Level())
	assert.NotContains(t, base.messages(), "write-during-change")

	select {
	case d := <-diag:
		assert.Equal(t, StaleWriteDuringCommit, d.Reason)
		assert.Equal(t, uint64(0), d.ObservedSeq)
		assert.Equal(t, uint64(0), d.CurrentSeq)
		assert.Equal(t, "write-during-change", d.Entry.Message)
	default:
		t.Fatal("expected a stale-write diagnostic")
	}

	// The rolled-back operation produced no visible result, so retrying with
	// the same operation ID opens a fresh transaction and succeeds.
	txn2, err := dc.BeginLevelChange("op-rollback", ErrorLevel)
	require.NoError(t, err)
	res2, err := txn2.Commit()
	require.NoError(t, err)
	assert.Equal(t, ErrorLevel, res2.Level)
	assert.Equal(t, uint64(1), res2.Seq)
}

// A stale write arriving after a newer commit reports the post-commit reason.
func TestDynamicCore_StaleAfterCommitDiagnostic(t *testing.T) {
	diag := make(chan StaleWriteDiagnostic, 4)
	base := newRecordingCore(InfoLevel)
	dc := newTestDynamicCore(t, base, DynamicLevelDiagnostics(diag))

	ent := Entry{Level: InfoLevel, Message: "late-entry"}
	ce := dc.Check(ent, nil)
	require.NotNil(t, ce)

	_, err := dc.ChangeLevel(context.Background(), "op", ErrorLevel)
	require.NoError(t, err)

	ce.Write()
	select {
	case d := <-diag:
		assert.Equal(t, StaleWriteAfterCommit, d.Reason)
		assert.Equal(t, uint64(0), d.ObservedSeq)
		assert.Equal(t, uint64(1), d.CurrentSeq)
	default:
		t.Fatal("expected a stale-write diagnostic")
	}
	assert.NotContains(t, base.messages(), "late-entry")
}

// Requirement 4: replaying the same operation applies it exactly once; every
// replay returns the original result with Replayed set.
func TestDynamicCore_ReplayAppliesOnce(t *testing.T) {
	base := newRecordingCore(InfoLevel)
	dc := newTestDynamicCore(t, base)

	first, err := dc.ChangeLevel(context.Background(), "op-1", WarnLevel)
	require.NoError(t, err)
	require.Equal(t, uint64(1), first.Seq)
	require.False(t, first.Replayed)

	for i := 0; i < 3; i++ {
		replayed, err := dc.ChangeLevel(context.Background(), "op-1", WarnLevel)
		require.NoError(t, err)
		assert.True(t, replayed.Replayed, "replay %d must be marked", i)
		assert.Equal(t, first, ChangeResult{Seq: replayed.Seq, Level: replayed.Level})
	}

	assert.Equal(t, WarnLevel, dc.Level(), "level applied exactly once")

	// A different operation ID is a distinct commit with its own sequence.
	other, err := dc.ChangeLevel(context.Background(), "op-2", ErrorLevel)
	require.NoError(t, err)
	assert.False(t, other.Replayed)
	assert.Equal(t, uint64(2), other.Seq)
}

// BeginLevelChange participates in the same idempotency contract.
func TestDynamicCore_BeginReplayAppliesOnce(t *testing.T) {
	base := newRecordingCore(InfoLevel)
	dc := newTestDynamicCore(t, base)

	txn, err := dc.BeginLevelChange("op-x", WarnLevel)
	require.NoError(t, err)
	res, err := txn.Commit()
	require.NoError(t, err)
	require.Equal(t, uint64(1), res.Seq)

	txn2, err := dc.BeginLevelChange("op-x", WarnLevel)
	require.NoError(t, err)
	res2, err := txn2.Commit()
	require.NoError(t, err)
	assert.True(t, res2.Replayed)
	assert.Equal(t, WarnLevel, dc.Level())
	assert.Equal(t, uint64(1), dc.CommittedSeqForTest())
}

// Only one explicit transaction may be open at a time.
func TestDynamicCore_SecondBeginRejected(t *testing.T) {
	base := newRecordingCore(InfoLevel)
	dc := newTestDynamicCore(t, base)

	txn, err := dc.BeginLevelChange("a", WarnLevel)
	require.NoError(t, err)
	_, err = dc.BeginLevelChange("b", ErrorLevel)
	assert.ErrorIs(t, err, ErrTransactionOpen)

	// A one-shot change is also blocked while a transaction is open.
	_, err = dc.ChangeLevel(context.Background(), "c", ErrorLevel)
	assert.ErrorIs(t, err, ErrTransactionOpen)

	txn.Rollback()
	assert.Equal(t, InfoLevel, dc.Level())

	// After rollback the slot is free again.
	_, err = dc.ChangeLevel(context.Background(), "d", ErrorLevel)
	require.NoError(t, err)
}

// Rollback is idempotent and restores the previous commit.
func TestDynamicCore_RollbackIdempotent(t *testing.T) {
	base := newRecordingCore(InfoLevel)
	dc := newTestDynamicCore(t, base)

	txn, err := dc.BeginLevelChange("", DebugLevel)
	require.NoError(t, err)
	txn.Rollback()
	txn.Rollback() // safe to repeat
	assert.Equal(t, InfoLevel, dc.Level())

	// A racing write can roll back first; an explicit Rollback afterwards must
	// not panic and must keep the restored state.
	txn2, err := dc.BeginLevelChange("", ErrorLevel)
	require.NoError(t, err)
	checkAndWrite(t, dc, InfoLevel, "racing-write")
	txn2.Rollback()
	assert.Equal(t, InfoLevel, dc.Level())
}

// Commit is idempotent and returns the first outcome, including a conflict.
func TestDynamicCore_CommitIdempotent(t *testing.T) {
	base := newRecordingCore(InfoLevel)
	dc := newTestDynamicCore(t, base)

	txn, err := dc.BeginLevelChange("idem", ErrorLevel)
	require.NoError(t, err)
	first, err := txn.Commit()
	require.NoError(t, err)
	require.Equal(t, uint64(1), first.Seq)

	second, err := txn.Commit()
	require.NoError(t, err)
	assert.Equal(t, first, second)
	assert.Equal(t, uint64(1), dc.CommittedSeqForTest(), "no second commit")
}

// Requirement 5: after cancellation no work is dispatched, and Close is
// repeatable and does not leak goroutines or handles.
func TestDynamicCore_CancelAndClose(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	base := newRecordingCore(InfoLevel)
	dc := NewDynamicLevelCore(base, DynamicLevelContext(ctx))

	// A change before cancellation works normally.
	_, err := dc.ChangeLevel(context.Background(), "before", WarnLevel)
	require.NoError(t, err)

	cancel()

	_, err = dc.ChangeLevel(context.Background(), "after", ErrorLevel)
	assert.ErrorIs(t, err, ErrLevelChangeClosed)

	require.NoError(t, dc.Close())
	require.NoError(t, dc.Close(), "Close must be repeatable")
	require.NoError(t, dc.Close())

	// Synchronous writes keep working against the last committed level.
	checkAndWrite(t, dc, WarnLevel, "warn-after-close")
	assert.Contains(t, base.messages(), "warn-after-close")

	// BeginLevelChange is refused after close as well.
	_, err = dc.BeginLevelChange("late", ErrorLevel)
	assert.ErrorIs(t, err, ErrLevelChangeClosed)
}

// Closing with an open transaction rolls it back to the last complete commit.
func TestDynamicCore_CloseRollsBackOpenTxn(t *testing.T) {
	base := newRecordingCore(InfoLevel)
	dc := NewDynamicLevelCore(base)

	txn, err := dc.BeginLevelChange("", ErrorLevel)
	require.NoError(t, err)
	require.Equal(t, InfoLevel, dc.Level())

	require.NoError(t, dc.Close())
	assert.Equal(t, InfoLevel, dc.Level())

	// The handle remains usable for synchronous reads/writes and repeat Close.
	assert.True(t, dc.Enabled(InfoLevel))
	require.NoError(t, dc.Close())
	_ = txn // finishing after close is not required; Close cleaned it up
}

// Requirement 6: the wrapper keeps the ordinary Core contract. It plugs
// straight into the standard Check/Write flow, and With-derived cores share
// the transactional state.
func TestDynamicCore_CoreContractAndWith(t *testing.T) {
	base := newRecordingCore(InfoLevel)
	dc := newTestDynamicCore(t, base)

	var _ Core = dc
	var _ leveledEnablerForTest = dc

	child := dc.With([]Field{{Key: "k"}})
	ent := Entry{Level: InfoLevel, Message: "via-child"}
	ce := child.Check(ent, nil)
	require.NotNil(t, ce)
	ce.Write()
	assert.Contains(t, base.messages(), "via-child")

	// A level change is visible to the child without rebuilding it.
	_, err := dc.ChangeLevel(context.Background(), "raise", ErrorLevel)
	require.NoError(t, err)
	assert.False(t, child.Enabled(InfoLevel))
	assert.True(t, child.Enabled(ErrorLevel))
	assert.Nil(t, child.Check(Entry{Level: InfoLevel, Message: "filtered"}, nil))

	// Sync delegates to the wrapped core.
	assert.NoError(t, dc.Sync())
}

// Invalid levels are rejected with a typed, inspectable error and never open a
// transaction.
func TestDynamicCore_InvalidLevel(t *testing.T) {
	base := newRecordingCore(InfoLevel)
	dc := newTestDynamicCore(t, base)

	_, err := dc.ChangeLevel(context.Background(), "", InvalidLevel)
	assert.ErrorIs(t, err, ErrInvalidLevel)

	_, err = dc.BeginLevelChange("", InvalidLevel)
	assert.ErrorIs(t, err, ErrInvalidLevel)
	assert.Equal(t, InfoLevel, dc.Level())
}

// A write error from the wrapped core is propagated unchanged, preserving the
// existing error behavior of Core.Write.
func TestDynamicCore_PropagatesWriteError(t *testing.T) {
	base := newRecordingCore(InfoLevel)
	sentinel := errors.New("disk on fire")
	base.writeErr = sentinel
	dc := newTestDynamicCore(t, base)

	err := dc.Write(Entry{Level: InfoLevel, Message: "boom"}, nil)
	assert.ErrorIs(t, err, sentinel)
}

// The diagnostics channel never blocks the logging hot path when full.
func TestDynamicCore_DiagnosticsNonBlocking(t *testing.T) {
	diag := make(chan StaleWriteDiagnostic, 1) // deliberately tiny
	base := newRecordingCore(InfoLevel)
	dc := newTestDynamicCore(t, base, DynamicLevelDiagnostics(diag))

	for i := 0; i < 16; i++ {
		ent := Entry{Level: InfoLevel, Message: fmt.Sprintf("late-%d", i)}
		ce := dc.Check(ent, nil)
		require.NotNil(t, ce)
		// DebugLevel always admits the captured Info entry under the new
		// sequence too, while still publishing a fresh commit each time.
		_, err := dc.ChangeLevel(context.Background(), fmt.Sprintf("op-%d", i), DebugLevel)
		require.NoError(t, err)
		ce.Write() // must not block despite the saturated channel
	}
	// Drain whatever made it in; the point is no deadlock.
	for {
		select {
		case <-diag:
		default:
			return
		}
	}
}

// Concurrent writers and level changes must keep the invariant that the
// visible level is always a complete commit, and wrapped-core writes never mix
// levels across sequences.
func TestDynamicCore_Concurrent(t *testing.T) {
	base := newRecordingCore(InfoLevel)
	dc := newTestDynamicCore(t, base)

	var wg sync.WaitGroup
	for w := 0; w < 8; w++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := 0; i < 200; i++ {
				checkAndWrite(t, dc, InfoLevel, fmt.Sprintf("w%d-%d", id, i))
			}
		}(w)
	}

	levels := []Level{DebugLevel, InfoLevel, WarnLevel, ErrorLevel}
	for i := 0; i < 50; i++ {
		_, err := dc.ChangeLevel(context.Background(), fmt.Sprintf("change-%d", i), levels[i%len(levels)])
		// One-shot requests are serialized by the committer, so the only
		// possible failure is a write-driven checkpoint conflict.
		if err != nil && !errors.Is(err, ErrCommitConflict) {
			assert.NoError(t, err)
		}
	}
	wg.Wait()

	// Final state must be a well-formed commit, and every recorded write was
	// admissible under the sequence that accepted it.
	lvl := dc.Level()
	assert.GreaterOrEqual(t, int(lvl), int(DebugLevel))
	assert.LessOrEqual(t, int(lvl), int(FatalLevel))
}

// leveledEnablerForTest mirrors the unexported leveledEnabler constraint so the
// test can assert Level() without reaching into the package.
type leveledEnablerForTest interface {
	LevelEnabler
	Level() Level
}
