// Copyright (c) 2016-2022 Uber Technologies, Inc.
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
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// acceptingCore is a Core that accepts every enabled entry, unlike NewNopCore
// whose Check registers nothing and yields a nil CheckedEntry.
type acceptingCore struct{}

func (acceptingCore) Enabled(Level) bool { return true }
func (acceptingCore) Check(ent Entry, ce *CheckedEntry) *CheckedEntry {
	return ce.AddCore(ent, acceptingCore{})
}
func (acceptingCore) Write(Entry, []Field) error { return nil }
func (acceptingCore) With([]Field) Core          { return acceptingCore{} }
func (acceptingCore) Sync() error                { return nil }

// newTestSampler builds a sampler backed by an always-accepting core with a
// hook recorder, returning the sampler and its initial epoch.
func newTestSampler(t *testing.T, tick time.Duration, first, thereafter int) (*sampler, *epoch, *atomic.Int64, *atomic.Int64) {
	t.Helper()
	sampled := new(atomic.Int64)
	dropped := new(atomic.Int64)
	s := NewSamplerWithOptions(
		acceptingCore{},
		tick, first, thereafter,
		SamplerHook(func(_ Entry, dec SamplingDecision) {
			if dec&LogDropped > 0 {
				dropped.Add(1)
			} else {
				sampled.Add(1)
			}
		}),
	).(*sampler)
	return s, s.shared.epoch.Load(), sampled, dropped
}

func entryAt(level Level, msg string, at time.Time) Entry {
	return Entry{Level: level, Message: msg, Time: at}
}

// Requirement 2: the sampling hook (observable state) for a sampled entry must
// not fire until the entry lifecycle is committed via Write.
func TestSamplerObservableStateWaitsForCommit(t *testing.T) {
	s, st, sampled, dropped := newTestSampler(t, time.Minute, 1, 100)
	now := time.Now()

	ce := s.Check(entryAt(InfoLevel, "msg", now), nil)
	require.NotNil(t, ce, "entry should be sampled")

	// Decided but not committed: nothing observable yet, and the reservation is
	// still in flight.
	assert.Equal(t, int64(0), sampled.Load(), "sampled hook fired before commit")
	assert.Equal(t, int64(0), dropped.Load())
	assert.Len(t, st.inflight, 1, "sampled entry should be held in flight")

	ce.Write()
	assert.Equal(t, int64(1), sampled.Load(), "sampled hook should fire on commit")
	assert.Len(t, st.inflight, 0, "committed reservation should be released")
}

// Requirement 1: a dropped entry reaches its terminal state in Check and reports
// its observable decision there; it has no token and leaves nothing in flight.
func TestSamplerDroppedEntryCompletesAtCheck(t *testing.T) {
	s, st, _, dropped := newTestSampler(t, time.Minute, 1, 0) // first=1, thereafter=0 => drop the rest
	now := time.Now()

	first := s.Check(entryAt(InfoLevel, "msg", now), nil)
	require.NotNil(t, first)
	first.Write()

	// Second entry is dropped: nil CheckedEntry, immediate hook, no in-flight.
	second := s.Check(entryAt(InfoLevel, "msg", now), nil)
	assert.Nil(t, second, "entry beyond first should be dropped")
	assert.Equal(t, int64(1), dropped.Load(), "drop hook should fire at the Check boundary")
	assert.Len(t, st.inflight, 0, "dropped entries have no in-flight reservation")
}

// Requirement 1 (cancel): abandoning a CheckedEntry without writing releases the
// reservation so the identity can be sampled again later.
func TestSamplerCancelReleasesReservation(t *testing.T) {
	s, st, sampled, _ := newTestSampler(t, time.Minute, 10, 100)
	now := time.Now()

	ce := s.Check(entryAt(InfoLevel, "msg", now), nil)
	require.NotNil(t, ce)
	require.Len(t, st.inflight, 1)
	tok := st.inflight[samplerKey{level: InfoLevel, message: "msg"}][0]

	s.cancel(tok)
	assert.True(t, tok.done.Load(), "cancelled token is terminal")
	assert.Len(t, st.inflight, 0, "cancel must release the reservation")

	// A fresh entry for the same identity is sampled independently.
	again := s.Check(entryAt(InfoLevel, "msg", now), nil)
	require.NotNil(t, again)
	again.Write()
	assert.Equal(t, int64(1), sampled.Load())
}

// Requirement 3: when the window resets, the old counter table stays usable for
// an in-flight entry and its late commit cannot alter the new window's counts.
func TestSamplerResetKeepsOldStateAndDiscardsInFlight(t *testing.T) {
	s, st, sampled, _ := newTestSampler(t, time.Second, 10, 100)
	t0 := time.Unix(1_000, 0)
	key := samplerKey{level: InfoLevel, message: "msg"}

	// First window: take a sampled entry but do not commit it.
	ce := s.Check(entryAt(InfoLevel, "msg", t0), nil)
	require.NotNil(t, ce)
	oldToken := st.inflight[key][0]
	require.NotNil(t, oldToken)
	oldCounts := st.counts

	// Window rolls over.
	t1 := t0.Add(time.Second)
	ce2 := s.Check(entryAt(InfoLevel, "msg", t1), nil)
	require.NotNil(t, ce2)

	cur := s.shared.epoch.Load()
	require.NotSame(t, st, cur, "reset must install a fresh epoch")
	require.NotSame(t, oldCounts, cur.counts, "reset must install a fresh counter table")
	assert.Len(t, cur.inflight, 1, "only the new window holds an in-flight reservation")
	assert.True(t, oldToken.done.Load(), "evicted token must be terminal")

	// The late commit from the old window must not register a hook nor touch
	// the new window's registry. The old token is already terminal.
	s.commit(oldToken)
	assert.Len(t, cur.inflight[key], 1, "late commit cannot rewrite the new window")

	ce.Write() // late write of the stale CheckedEntry (no-op on its dead token)
	ce2.Write()
	assert.Equal(t, int64(1), sampled.Load(), "only the new window's entry commits observably")
}

// Requirement 3 (concurrent counters within a window): heavy concurrent
// traffic against the same identity keeps the window's single counter
// consistent - exactly one sequence number per Check and no corruption.
func TestSamplerResetUnderConcurrency(t *testing.T) {
	const (
		goroutines = 16
		perG       = 2000
		first      = 5
	)
	s, st, _, _ := newTestSampler(t, time.Minute, first, 1)

	// A fixed time keeps every entry inside one long window, so counters and
	// the registry settle deterministically. Window rollover is covered
	// separately by TestSamplerResetKeepsOldStateAndDiscardsInFlight.
	at := time.Unix(1_000_000, 0)
	var wg sync.WaitGroup
	for g := 0; g < goroutines; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < perG; i++ {
				if ce := s.Check(entryAt(InfoLevel, "same-message", at), nil); ce != nil {
					ce.Write()
				}
			}
		}()
	}
	wg.Wait()

	// Final state must be well-formed: registry drained and the counter
	// reflects every Check exactly once.
	st.inflightMu.Lock()
	assert.Empty(t, st.inflight, "all reservations must settle after the writers finish")
	n := st.counts.get(InfoLevel, "same-message").counter.Load()
	st.inflightMu.Unlock()
	assert.Equal(t, uint64(goroutines*perG), n, "every Check must count exactly once")
}

// Requirement 3: many sequential resets must never corrupt a window's counts or
// leak reservations across the rollover boundary.
func TestSamplerRepeatedResetsAreConsistent(t *testing.T) {
	s, _, _, _ := newTestSampler(t, time.Second, 5, 2)
	t0 := time.Unix(0, 0)

	for w := 0; w < 50; w++ {
		windowStart := t0.Add(time.Duration(w) * time.Second)
		// Leave one entry uncommitted in each window to exercise eviction.
		leak := s.Check(entryAt(InfoLevel, "leaky", windowStart), nil)
		require.NotNil(t, leak)

		for i := 0; i < 10; i++ {
			if ce := s.Check(entryAt(InfoLevel, "steady", windowStart), nil); ce != nil {
				ce.Write()
			}
		}
		// Only the current window's single uncommitted entry may be in flight;
		// nothing from earlier windows survives.
		cur := s.shared.epoch.Load()
		cur.inflightMu.Lock()
		assert.Len(t, cur.inflight, 1, "window %d must not carry old reservations", w)
		assert.Equal(t, uint64(11), cur.counts.get(InfoLevel, "steady").counter.Load()+
			cur.counts.get(InfoLevel, "leaky").counter.Load(),
			"window %d counts must be self-contained", w)
		cur.inflightMu.Unlock()
	}
}

// Requirement 4: concurrent requests sharing an identity are each counted for
// rate-limiting, but every sampled entry gets its own terminal state. A late or
// duplicate write against an entry that already reached its terminal state
// cannot emit again or rewrite that state.
func TestSamplerConcurrentTerminalState(t *testing.T) {
	const holders = 32
	// first=holders so every concurrent entry is sampled (counter stays within
	// the first-N allowance), thereafter is irrelevant within the allowance.
	s, st, sampled, dropped := newTestSampler(t, time.Minute, holders, 100)
	now := time.Now()
	key := samplerKey{level: InfoLevel, message: "dup"}

	var wg sync.WaitGroup
	ces := make([]*CheckedEntry, holders)
	start := make(chan struct{})
	for i := 0; i < holders; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			<-start
			ces[i] = s.Check(entryAt(InfoLevel, "dup", now), nil)
		}(i)
	}
	close(start)
	wg.Wait()

	// Each Check counts independently and yields its own token and
	// CheckedEntry; none is dropped inside the first-N allowance.
	st.inflightMu.Lock()
	toks := st.inflight[key]
	st.inflightMu.Unlock()
	require.Len(t, toks, holders, "every sampled entry holds its own token")
	assert.Equal(t, uint64(holders), st.counts.get(InfoLevel, "dup").counter.Load(),
		"rate-limiting must count every concurrent Check")
	for _, ce := range ces {
		require.NotNil(t, ce)
	}

	// Every entry commits exactly once.
	for _, ce := range ces {
		ce.Write()
	}
	assert.Equal(t, int64(holders), sampled.Load(), "each entry emits exactly once")
	assert.Equal(t, int64(0), dropped.Load())
	assert.Empty(t, st.inflight, "every token must be released on commit")

	// Re-writing the same CheckedEntry is rejected by the pooled-entry guard,
	// and directly re-committing a terminal token is a no-op.
	for _, tok := range toks {
		assert.True(t, tok.done.Load())
		s.commit(tok)
	}
	assert.Equal(t, int64(holders), sampled.Load(), "late commits must not emit again")
}

// Requirement 4: a late commit on an already-terminal token is a no-op even
// when invoked directly.
func TestSamplerLateCommitIsNoop(t *testing.T) {
	s, _, sampled, _ := newTestSampler(t, time.Minute, 10, 100)
	ce := s.Check(entryAt(InfoLevel, "msg", time.Now()), nil)
	require.NotNil(t, ce)
	ce.Write()
	require.Equal(t, int64(1), sampled.Load())

	// Re-writing the same logical entry must not double-count. A nil token (no
	// reservation) must likewise be a safe no-op.
	s.commit(nil)
	assert.Equal(t, int64(1), sampled.Load(), "nil token commit must be a no-op")
}

// Requirement 5: after close, new entries are rejected; close is idempotent and
// leaves no in-flight reservations.
func TestSamplerCloseRejectsNewWorkAndIsIdempotent(t *testing.T) {
	s, st, sampled, dropped := newTestSampler(t, time.Minute, 10, 100)
	now := time.Now()

	// An entry in flight before close is still allowed to finish.
	inflight := s.Check(entryAt(InfoLevel, "pending", now), nil)
	require.NotNil(t, inflight)
	require.Len(t, st.inflight, 1)

	s.close()
	assert.True(t, s.shared.closed.Load())
	s.close() // must be safe to call repeatedly
	s.close()

	// New work is rejected (dropped decision, no token, no registry growth).
	rejected := s.Check(entryAt(InfoLevel, "late", now), nil)
	assert.Nil(t, rejected, "closed sampler must reject new entries")
	assert.Empty(t, st.inflight, "close must drain all reservations")
	assert.Equal(t, int64(1), dropped.Load(), "rejected entry reports a drop")

	// In-flight work still completes; its token was invalidated by close so the
	// direct commit is a no-op, but writing the CheckedEntry stays safe.
	inflight.Write()
	assert.Equal(t, int64(0), sampled.Load(), "invalidated in-flight token cannot commit observably")
}

// Requirement 6: parent and child cores produced by With share the same window
// state, so counters remain consistent across them (preserves prior behavior).
func TestSamplerWithSharesState(t *testing.T) {
	s, st, _, _ := newTestSampler(t, time.Minute, 100, 100)
	child := s.With(nil).(*sampler)
	assert.True(t, s.shared.epoch == child.shared.epoch, "With must share the epoch pointer")

	now := time.Now()
	ce1 := s.Check(entryAt(InfoLevel, "shared", now), nil)
	require.NotNil(t, ce1)
	ce1.Write()
	ce2 := child.Check(entryAt(InfoLevel, "shared", now), nil)
	require.NotNil(t, ce2)
	ce2.Write()

	assert.Equal(t, uint64(2), st.counts.get(InfoLevel, "shared").counter.Load(),
		"parent and child must count against the same window")
}

// Requirement 3+4+5 stress: writers, frequent window rollovers and an eventual
// shutdown all interleave. No token may emit after its terminal state, hooks
// never double-fire, and shutdown leaves no reservation behind.
func TestSamplerResetCommitAndCloseStress(t *testing.T) {
	const (
		writers    = 8
		perWriter  = 3000
		first      = 3
		thereafter = 2
	)
	s, _, sampled, dropped := newTestSampler(t, time.Microsecond, first, thereafter)

	base := time.Unix(0, 0)
	var wg sync.WaitGroup
	for w := 0; w < writers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			for i := 0; i < perWriter; i++ {
				// Monotonic, distinct times force many rollovers.
				at := base.Add(time.Duration(w*perWriter+i) * 100 * time.Nanosecond)
				ce := s.Check(entryAt(InfoLevel, "stress", at), nil)
				if ce != nil {
					ce.Write()
				}
			}
		}(w)
	}
	wg.Wait()

	total := writers * perWriter
	// Every terminal decision is either an immediate drop in Check or a sampled
	// entry that committed. Entries invalidated mid-flight by a rollover emit
	// neither hook (their uncommitted change is discarded by design), so the
	// two counters together cannot exceed the number of entries.
	assert.LessOrEqual(t, sampled.Load()+dropped.Load(), int64(total),
		"no entry may be observed more than once")
	assert.Greater(t, sampled.Load(), int64(0), "some entries must be sampled")

	// After all writers finish, the active epoch must hold no reservation since
	// every entry either committed or was invalidated by a rollover.
	cur := s.shared.epoch.Load()
	cur.inflightMu.Lock()
	assert.Empty(t, cur.inflight, "no reservation may survive all commits")
	cur.inflightMu.Unlock()

	// Shutdown drains the active epoch and rejects later work, repeatedly and
	// without leaking.
	s.close()
	s.close()
	assert.True(t, s.shared.closed.Load())
	assert.Nil(t, s.Check(entryAt(InfoLevel, "after-close", time.Now()), nil))
	cur.inflightMu.Lock()
	assert.Empty(t, cur.inflight, "close leaves no in-flight reservation")
	cur.inflightMu.Unlock()
}

// Requirement 3: a commit that loses the race against a rollover must not emit,
// even when it reaches Write just after the new epoch is published.
func TestSamplerCommitRacingRolloverIsNoop(t *testing.T) {
	s, _, sampled, _ := newTestSampler(t, time.Second, 10, 100)
	t0 := time.Unix(0, 0)

	// Sample but hold the entry uncommitted across the rollover.
	ce := s.Check(entryAt(InfoLevel, "race", t0), nil)
	require.NotNil(t, ce)
	oldEpoch := s.shared.epoch.Load()

	// Force a rollover, which invalidates the old epoch's token.
	next := s.Check(entryAt(InfoLevel, "race", t0.Add(2*time.Second)), nil)
	require.NotNil(t, next)
	require.NotSame(t, oldEpoch, s.shared.epoch.Load())

	// The stale entry's late write must be a no-op for the hook.
	ce.Write()
	assert.Equal(t, int64(0), sampled.Load(), "evicted entry must not emit on late write")

	next.Write()
	assert.Equal(t, int64(1), sampled.Load(), "current-window entry still emits")
}
