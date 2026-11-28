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
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
)

// Sentinel errors returned by the transactional dynamic-level core.
//
// Callers may inspect these with [errors.Is] to distinguish a rolled-back
// change or a closed core from ordinary failures. They are intentionally
// additive, so code written against an ordinary [Core] keeps compiling and
// behaving the same way.
var (
	// ErrLevelChangeClosed is returned when an operation is attempted after the
	// DynamicCore has been closed or its context has been canceled.
	ErrLevelChangeClosed = errors.New("zapcore: dynamic level core is closed")

	// ErrCommitConflict is returned when a level change cannot reach its
	// checkpoint because a concurrent write raced it. The change is rolled
	// back to the previous complete commit, which remains the published,
	// visible state throughout, so no partial change is ever observable.
	ErrCommitConflict = errors.New("zapcore: dynamic level change conflicted with a concurrent write")

	// ErrInvalidLevel is returned when a level change targets a level outside
	// the range Zap understands.
	ErrInvalidLevel = errors.New("zapcore: invalid logging level")

	// ErrTransactionOpen is returned when a level change is requested while
	// another transaction opened with BeginLevelChange is still open.
	ErrTransactionOpen = errors.New("zapcore: another level change transaction is open")
)

// StaleWriteReason explains why an entry carrying an old commit sequence was
// discarded instead of being written.
type StaleWriteReason uint8

const (
	// StaleWriteAfterCommit means a newer level change had already reached its
	// checkpoint when the entry was written. The entry belongs to a superseded
	// commit and is dropped.
	StaleWriteAfterCommit StaleWriteReason = iota

	// StaleWriteDuringCommit means the entry was in flight while a level change
	// transaction was open. The change is rolled back to the previous complete
	// commit and the entry is dropped.
	StaleWriteDuringCommit
)

// String returns a human readable description of the reason.
func (r StaleWriteReason) String() string {
	switch r {
	case StaleWriteAfterCommit:
		return "write arrived after a newer commit"
	case StaleWriteDuringCommit:
		return "write arrived during an in-flight level change"
	default:
		return fmt.Sprintf("StaleWriteReason(%d)", int(r))
	}
}

// StaleWriteDiagnostic describes an entry that was discarded because it
// carried a commit sequence older than the one currently in effect. This is
// the diagnostic information retained when a dynamic level change races a
// write.
type StaleWriteDiagnostic struct {
	// Entry is the entry that failed to commit. Fields are not retained; see
	// [Core.Write] for the pooling constraints on Fields.
	Entry Entry
	// ObservedSeq is the commit sequence the entry was checked against.
	ObservedSeq uint64
	// CurrentSeq is the commit sequence that was in effect when the entry was
	// written.
	CurrentSeq uint64
	// Reason explains when the stale write was observed.
	Reason StaleWriteReason
}

// ChangeResult reports the outcome of a transactional level change.
type ChangeResult struct {
	// Seq is the sequence of the commit in effect after the call. On a
	// successful change it is the new sequence; on a rolled-back change it is
	// the sequence of the previous complete commit.
	Seq uint64
	// Level is the level in effect after the call.
	Level Level
	// Replayed is true when the same operation ID had already produced a
	// visible result. Replaying an operation never applies the change twice;
	// the original result is returned instead.
	Replayed bool
}

// commitPhase marks whether a levelState is a complete commit or an
// in-progress transaction.
type commitPhase uint8

const (
	phaseCommitted commitPhase = iota
	phaseInflight
)

// levelState is an immutable, atomically published snapshot.
//
// A transaction is a two-phase commit. BeginLevelChange first publishes an
// inflight snapshot (same sequence as the last committed state); Commit then
// publishes the candidate as a new committed sequence, while a racing write
// (or an explicit Rollback) restores the previous state. Every transition is a
// single atomic pointer swap, so callers never observe a half-applied change:
// they see only complete committed snapshots, plus a transient inflight marker
// that concurrent writes use to reject the transaction.
//
// Enabled and Check read the same snapshot, so core enablement and level
// filtering for one log call always use the same commit sequence.
type levelState struct {
	seq   uint64
	level Level
	phase commitPhase
	// prev is the previous complete state, retained on an inflight snapshot so
	// a rollback restores exactly the last good commit.
	prev *levelState
}

// DynamicLevelOption customizes a [DynamicCore].
type DynamicLevelOption interface {
	applyDynamicLevel(*dynamicLevelConfig)
}

type dynamicLevelOptionFunc func(*dynamicLevelConfig)

func (f dynamicLevelOptionFunc) applyDynamicLevel(c *dynamicLevelConfig) { f(c) }

type dynamicLevelConfig struct {
	ctx             context.Context
	diagnostics     chan<- StaleWriteDiagnostic
	diagnosticsHook func(StaleWriteDiagnostic)
	requestQueue    int
}

// DynamicLevelContext sets the context governing the background committer.
// When it is canceled, no further level changes are dispatched and the
// committer goroutine exits. It does not cancel in-flight writes, which remain
// synchronous [Core.Write] calls.
//
// Defaults to [context.Background].
func DynamicLevelContext(ctx context.Context) DynamicLevelOption {
	return dynamicLevelOptionFunc(func(c *dynamicLevelConfig) {
		c.ctx = ctx
	})
}

// DynamicLevelDiagnostics routes diagnostic information about discarded stale
// writes to the given channel. Sends are non-blocking: if the channel is full
// the diagnostic is dropped rather than stalling the logging hot path.
func DynamicLevelDiagnostics(ch chan<- StaleWriteDiagnostic) DynamicLevelOption {
	return dynamicLevelOptionFunc(func(c *dynamicLevelConfig) {
		c.diagnostics = ch
	})
}

// DynamicLevelDiagnosticsHook registers a function invoked with every stale
// write diagnostic. The hook must be non-blocking and must not log back
// through the same core.
func DynamicLevelDiagnosticsHook(hook func(StaleWriteDiagnostic)) DynamicLevelOption {
	return dynamicLevelOptionFunc(func(c *dynamicLevelConfig) {
		c.diagnosticsHook = hook
	})
}

// DynamicLevelRequestQueueSize sets the buffer size of the channel used to
// dispatch level changes to the background committer.
//
// Defaults to 64.
func DynamicLevelRequestQueueSize(n int) DynamicLevelOption {
	return dynamicLevelOptionFunc(func(c *dynamicLevelConfig) {
		c.requestQueue = n
	})
}

// maxReplayedOps bounds the table that deduplicates replayed operations, so
// memory stays flat even under an unbounded number of unique operation IDs.
const maxReplayedOps = 1024

// commitRequest is one one-shot transactional level change, dispatched to the
// single-writer committer goroutine.
type commitRequest struct {
	ctx  context.Context
	opID string
	from uint64 // sequence observed by the caller
	to   Level
	resp chan commitResponse
}

type commitResponse struct {
	result ChangeResult
	err    error
}

// DynamicCore is a [Core] wrapper whose level can be changed transactionally
// at runtime.
//
// A level change is an atomic enabled -> log -> checkpoint progression:
//
//   - enabled decides whether the new level is admissible,
//   - log ([BeginLevelChange]) publishes an inflight snapshot carrying the
//     candidate but not yet committed,
//   - checkpoint ([LevelChangeTxn.Commit]) publishes the candidate in one
//     atomic swap, or restores the previous commit on a racing write.
//
// Each successful checkpoint gets a monotonically increasing commit sequence.
// Core enablement and level filtering share the sequence for any given log
// call, and an entry reaching [Core.Write] on an old or inflight sequence can
// never become visible: it is discarded and reported through the configured
// diagnostics.
//
// [DynamicCore.ChangeLevel] runs the whole progression as a single one-shot
// operation. DynamicCore is safe for concurrent use.
type DynamicCore struct {
	base Core

	// state is the atomically published snapshot. Hot-path reads
	// (Enabled/Check/Write) are lock-free.
	state atomic.Pointer[levelState]

	cancel      context.CancelFunc
	ctx         context.Context // internal context governing the committer
	requests    chan commitRequest
	stop        chan struct{} // closed to ask the committer to stop
	done        chan struct{} // closed when the committer has exited
	diagnostics chan<- StaleWriteDiagnostic
	hook        func(StaleWriteDiagnostic)

	closeOnce sync.Once
	// stopOnce owns the close(stop) transition. It is distinct from closeOnce
	// so the context watcher and Close() can both request shutdown without one
	// blocking on the other's once-body.
	stopOnce sync.Once

	mu              sync.Mutex
	openTxn         *LevelChangeTxn
	nextSeq         uint64
	replayedResults map[string]ChangeResult
}

var (
	_ Core           = (*DynamicCore)(nil)
	_ leveledEnabler = (*DynamicCore)(nil)
)

// NewDynamicLevelCore wraps base in a core whose level can be changed
// transactionally. The initial level is taken from base via [LevelOf].
func NewDynamicLevelCore(base Core, opts ...DynamicLevelOption) *DynamicCore {
	cfg := dynamicLevelConfig{
		ctx:          context.Background(),
		requestQueue: 64,
	}
	for _, opt := range opts {
		opt.applyDynamicLevel(&cfg)
	}
	if cfg.requestQueue <= 0 {
		cfg.requestQueue = 64
	}

	ctx, cancel := context.WithCancel(cfg.ctx)
	dc := &DynamicCore{
		base:            base,
		cancel:          cancel,
		ctx:             ctx,
		requests:        make(chan commitRequest, cfg.requestQueue),
		stop:            make(chan struct{}),
		done:            make(chan struct{}),
		diagnostics:     cfg.diagnostics,
		hook:            cfg.diagnosticsHook,
		nextSeq:         1, // the initial snapshot is sequence 0; first commit is 1
		replayedResults: make(map[string]ChangeResult),
	}
	dc.state.Store(&levelState{seq: 0, level: LevelOf(base), phase: phaseCommitted})

	// Both parent-context cancellation and Close() stop the committer. The
	// watcher only signals shutdown and exits once the internal context is
	// done, so it never outlives the core.
	go func() {
		<-ctx.Done()
		dc.signalStop()
	}()
	go dc.run()

	return dc
}

// signalStop closes the stop channel exactly once. Safe to call from the
// context watcher or from Close concurrently.
func (dc *DynamicCore) signalStop() {
	dc.stopOnce.Do(func() { close(dc.stop) })
}

// Enabled reports whether logging at lvl is enabled under the current
// committed level. An open transaction keeps the previous level in force.
func (dc *DynamicCore) Enabled(lvl Level) bool {
	return lvl >= dc.committed().level
}

// Level returns the currently committed level.
func (dc *DynamicCore) Level() Level {
	return dc.committed().level
}

// committed returns the latest complete commit, transparently skipping a
// transient inflight snapshot.
func (dc *DynamicCore) committed() *levelState {
	snap := dc.state.Load()
	if snap.phase == phaseInflight {
		return snap.prev
	}
	return snap
}

// With returns a core carrying additional structured context. The derived core
// shares the same transactional state, so level changes stay visible to it.
func (dc *DynamicCore) With(fields []Field) Core {
	return &dynamicChildCore{
		DynamicCore: dc,
		core:        dc.base.With(fields),
	}
}

// Check adds the core to ce when the entry's level is enabled by the snapshot
// currently in effect. The snapshot -- and therefore its commit sequence -- is
// loaded exactly once, so the enablement decision and the level filter can
// never disagree for this call.
func (dc *DynamicCore) Check(ent Entry, ce *CheckedEntry) *CheckedEntry {
	return dc.checkWith(ent, ce, dc.base)
}

func (dc *DynamicCore) checkWith(ent Entry, ce *CheckedEntry, core Core) *CheckedEntry {
	snap := dc.committed()
	if ent.Level < snap.level {
		return ce
	}
	return ce.AddCore(ent, &checkedDynamicCore{dc: dc, seq: snap.seq, core: core})
}

// Sync flushes the wrapped core.
func (dc *DynamicCore) Sync() error {
	return dc.base.Sync()
}

// Write implements [Core]. Callers are expected to go through Check first; a
// direct Write is admitted against the currently committed sequence and is
// still subject to the same stale-sequence discard rules.
func (dc *DynamicCore) Write(ent Entry, fields []Field) error {
	return dc.writeWithSeq(dc.committed().seq, dc.base, ent, fields)
}

// writeWithSeq writes ent only if seq still identifies the committed state.
// Entries that lost the race are discarded with diagnostics and never reach
// the wrapped core, so a superseded or rolled-back commit cannot produce a
// visible log line.
func (dc *DynamicCore) writeWithSeq(seq uint64, core Core, ent Entry, fields []Field) error {
	snap := dc.state.Load()

	// An inflight transaction built on the sequence this entry was checked
	// against: abort the transaction, restore the previous complete commit,
	// and drop the entry with diagnostics.
	if snap.phase == phaseInflight && snap.seq == seq {
		dc.abortInflight(snap, ent, seq)
		return nil
	}

	// A newer commit already landed: the entry belongs to a superseded commit.
	// (An inflight snapshot always keeps the previous sequence, so it can never
	// reach this branch with a matching entry.)
	if snap.phase == phaseCommitted && snap.seq != seq {
		dc.reportStale(ent, seq, snap.seq, StaleWriteAfterCommit)
		return nil
	}

	return core.Write(ent, fields)
}

// abortInflight restores the previous complete commit after a write raced an
// open transaction. The CAS ensures only the racing write that observes this
// exact inflight snapshot performs the rollback; [LevelChangeTxn.Commit] later
// detects the restored state and reports the conflict.
func (dc *DynamicCore) abortInflight(inflight *levelState, ent Entry, seq uint64) {
	if dc.state.CompareAndSwap(inflight, inflight.prev) {
		dc.mu.Lock()
		if dc.openTxn != nil && dc.openTxn.inflight == inflight {
			dc.openTxn.aborted.Store(true)
		}
		dc.mu.Unlock()
		dc.reportStale(ent, seq, inflight.prev.seq, StaleWriteDuringCommit)
		return
	}

	// The checkpoint settled first. Classify against whatever state is now
	// committed rather than mislabeling it as an in-flight conflict.
	snap := dc.state.Load()
	dc.reportStale(ent, seq, snap.seq, StaleWriteAfterCommit)
}

func (dc *DynamicCore) reportStale(ent Entry, observed, current uint64, reason StaleWriteReason) {
	diag := StaleWriteDiagnostic{
		Entry:       ent,
		ObservedSeq: observed,
		CurrentSeq:  current,
		Reason:      reason,
	}
	if dc.hook != nil {
		dc.hook(diag)
	}
	if dc.diagnostics != nil {
		select {
		case dc.diagnostics <- diag:
		default: // never block the logging hot path
		}
	}
}

// ChangeLevel applies a one-shot transactional level change: enabled -> log ->
// checkpoint in a single call. It returns the resulting commit.
//
// The new level is only made visible at checkpoint, in one atomic state swap,
// so callers never observe a partially applied change. If a write races the
// transaction the checkpoint fails and the change is rolled back to the
// previous complete commit, returning [ErrCommitConflict].
//
// When opID is non-empty the operation is idempotent: replaying the same
// operation ID returns the original [ChangeResult] with Replayed set to true
// instead of applying the change a second time.
//
// For explicit control over the three phases (for example to interleave work
// between log and checkpoint), use [DynamicCore.BeginLevelChange].
func (dc *DynamicCore) ChangeLevel(ctx context.Context, opID string, level Level) (ChangeResult, error) {
	if level < _minLevel || level > _maxLevel {
		return ChangeResult{}, fmt.Errorf("%w: %d", ErrInvalidLevel, int(level))
	}

	snap := dc.committed()
	req := commitRequest{
		ctx:  ctx,
		opID: opID,
		from: snap.seq,
		to:   level,
		resp: make(chan commitResponse, 1),
	}

	if dc.isClosed() {
		return ChangeResult{}, ErrLevelChangeClosed
	}

	select {
	case dc.requests <- req:
	case <-dc.stop:
		return ChangeResult{}, ErrLevelChangeClosed
	case <-ctx.Done():
		return ChangeResult{}, ctx.Err()
	}

	select {
	case resp := <-req.resp:
		return resp.result, resp.err
	case <-dc.stop:
		return ChangeResult{}, ErrLevelChangeClosed
	case <-ctx.Done():
		return ChangeResult{}, ctx.Err()
	}
}

// isClosed reports whether shutdown has been requested, either through Close
// or cancellation of the governing context. The internal context is canceled
// synchronously on both paths, so this does not depend on goroutine scheduling.
func (dc *DynamicCore) isClosed() bool {
	select {
	case <-dc.ctx.Done():
		return true
	default:
		return false
	}
}

// BeginLevelChange opens a level-change transaction and runs its first two
// phases: enabled (admissibility of level) and log (publishing an inflight
// snapshot). The candidate level is not visible until [LevelChangeTxn.Commit]
// reaches the checkpoint; [DynamicCore.Enabled] keeps reporting the previous
// level in the meantime.
//
// The returned transaction must be finished with Commit or Rollback. A
// transaction opened with opID participates in the same idempotency as
// [DynamicCore.ChangeLevel]: reusing an operation ID returns the previously
// recorded result instead of opening a new transaction.
func (dc *DynamicCore) BeginLevelChange(opID string, level Level) (*LevelChangeTxn, error) {
	if level < _minLevel || level > _maxLevel {
		return nil, fmt.Errorf("%w: %d", ErrInvalidLevel, int(level))
	}
	if dc.isClosed() {
		return nil, ErrLevelChangeClosed
	}

	dc.mu.Lock()
	defer dc.mu.Unlock()

	if opID != "" {
		if prev, ok := dc.replayedResults[opID]; ok {
			prev.Replayed = true
			return &LevelChangeTxn{dc: dc, cached: &prev, opID: opID}, nil
		}
	}
	if dc.openTxn != nil {
		return nil, ErrTransactionOpen
	}

	current := dc.committed()
	inflight := &levelState{
		seq:   current.seq,
		level: level,
		phase: phaseInflight,
		prev:  current,
	}
	dc.state.Store(inflight)

	txn := &LevelChangeTxn{
		dc:       dc,
		opID:     opID,
		from:     current.seq,
		to:       level,
		inflight: inflight,
	}
	dc.openTxn = txn
	return txn, nil
}

// run is the single-writer committer loop for one-shot ChangeLevel requests.
// Serializing commits here is what makes enabled -> log -> checkpoint an
// atomic progression: the candidate state exists only as a local variable
// until it is published atomically.
func (dc *DynamicCore) run() {
	defer close(dc.done)
	for {
		select {
		case <-dc.stop:
			return
		case req := <-dc.requests:
			resp := dc.processRequest(req)
			select {
			case req.resp <- resp:
			case <-dc.stop:
				return
			}
		}
	}
}

func (dc *DynamicCore) processRequest(req commitRequest) commitResponse {
	dc.mu.Lock()
	defer dc.mu.Unlock()

	if req.opID != "" {
		if prev, ok := dc.replayedResults[req.opID]; ok {
			prev.Replayed = true
			return commitResponse{result: prev}
		}
	}

	if dc.openTxn != nil {
		restored := dc.committed()
		return commitResponse{
			result: ChangeResult{Seq: restored.seq, Level: restored.level},
			err:    ErrTransactionOpen,
		}
	}

	// enabled: operate on the live committed snapshot. If another committed
	// change already advanced the sequence, this request is stale. A conflict
	// produces no visible result, so it must not consume the operation ID:
	// callers are free to retry with the same ID.
	current := dc.committed()
	if current.seq != req.from {
		result := ChangeResult{Seq: current.seq, Level: current.level}
		return commitResponse{
			result: result,
			err:    fmt.Errorf("%w: expected seq %d, found seq %d", ErrCommitConflict, req.from, current.seq),
		}
	}

	if req.to < _minLevel || req.to > _maxLevel {
		return commitResponse{err: fmt.Errorf("%w: %d", ErrInvalidLevel, int(req.to))}
	}

	// log -> checkpoint: publish inflight then settle immediately. A racing
	// write in this window rolls the state back via abortInflight, which the
	// check below detects. The one-shot transaction is self-contained and not
	// registered in openTxn, which is reserved for explicit BeginLevelChange
	// handles; its tiny inflight window only needs the state marker.
	inflight := &levelState{
		seq:   current.seq,
		level: req.to,
		phase: phaseInflight,
		prev:  current,
	}
	txn := &LevelChangeTxn{dc: dc, opID: req.opID, from: current.seq, to: req.to, inflight: inflight}
	dc.state.Store(inflight)

	result, err := txn.commitLocked()
	return commitResponse{result: result, err: err}
}

// recordReplayLocked stores the visible result of an operation ID so later
// replays return it instead of applying the change again. The table is bounded
// to keep memory usage flat under unbounded unique IDs.
func (dc *DynamicCore) recordReplayLocked(opID string, result ChangeResult) {
	if opID == "" {
		return
	}
	if len(dc.replayedResults) >= maxReplayedOps {
		// Evict one arbitrary entry. Any eviction preserves correctness for the
		// IDs that remain tracked.
		for id := range dc.replayedResults {
			delete(dc.replayedResults, id)
			break
		}
	}
	dc.replayedResults[opID] = result
}

// Close stops dispatching work and releases the committer goroutine. It is
// idempotent: repeat calls return without error and without leaking handles.
// After Close, level changes fail with [ErrLevelChangeClosed]; synchronous
// writes through existing loggers keep working against the last committed
// level.
func (dc *DynamicCore) Close() error {
	dc.closeOnce.Do(func() {
		dc.mu.Lock()
		// An abandoned open transaction is rolled back so the last complete
		// commit remains the visible state.
		if dc.openTxn != nil {
			if snap := dc.state.Load(); snap.phase == phaseInflight {
				dc.state.Store(snap.prev)
			}
			dc.openTxn = nil
		}
		dc.mu.Unlock()

		dc.cancel()
		dc.signalStop()
		<-dc.done // committer observed stop and exited; watcher exits via ctx
	})
	return nil
}

// LevelChangeTxn is an in-progress level change. It is produced by
// [DynamicCore.BeginLevelChange] and must be finished with Commit or Rollback.
type LevelChangeTxn struct {
	dc       *DynamicCore
	opID     string
	from     uint64
	to       Level
	inflight *levelState
	aborted  atomic.Bool
	finished atomic.Bool
	cached   *ChangeResult // set when constructed from a replayed opID

	// Outcome of the first Commit, returned unchanged on repeated calls.
	commitResult ChangeResult
	commitErr    error
}

// Commit reaches the checkpoint. If no write raced the transaction it
// publishes the candidate level under a fresh commit sequence and returns it;
// otherwise it restores the previous complete commit and returns
// [ErrCommitConflict].
//
// Commit is idempotent: a second call returns the result of the first without
// applying anything again.
func (t *LevelChangeTxn) Commit() (ChangeResult, error) {
	t.dc.mu.Lock()
	defer t.dc.mu.Unlock()
	return t.commitLocked()
}

func (t *LevelChangeTxn) commitLocked() (ChangeResult, error) {
	if t.cached != nil {
		return *t.cached, nil
	}
	if !t.finished.CompareAndSwap(false, true) {
		// Repeated Commit: replay the exact first outcome without applying
		// anything again.
		return t.commitResult, t.commitErr
	}
	if t.dc.openTxn == t {
		t.dc.openTxn = nil
	}

	// A racing write restored the previous complete commit. A conflict
	// produces no visible result, so the operation ID is not consumed: a
	// retry with the same ID opens a fresh transaction.
	if t.aborted.Load() || t.dc.state.Load() != t.inflight {
		restored := t.inflight.prev
		result := ChangeResult{Seq: restored.seq, Level: restored.level}
		t.commitResult = result
		t.commitErr = fmt.Errorf("%w: rolled back to seq %d", ErrCommitConflict, restored.seq)
		t.dc.reportStale(
			Entry{Level: t.to, Message: "level-change checkpoint rolled back"},
			t.from,
			restored.seq,
			StaleWriteDuringCommit,
		)
		return result, t.commitErr
	}

	// Checkpoint: publish the candidate in one atomic swap.
	candidate := &levelState{seq: t.dc.nextSeq, level: t.to, phase: phaseCommitted}
	t.dc.state.Store(candidate)
	t.dc.nextSeq++

	result := ChangeResult{Seq: candidate.seq, Level: candidate.level}
	t.commitResult = result
	t.dc.recordReplayLocked(t.opID, result)
	return result, nil
}

// Rollback abandons the transaction and restores the previous complete commit.
// It is idempotent and safe to call after a racing write already triggered a
// rollback.
func (t *LevelChangeTxn) Rollback() {
	t.dc.mu.Lock()
	defer t.dc.mu.Unlock()

	if t.cached != nil {
		return
	}
	if !t.finished.CompareAndSwap(false, true) {
		return
	}
	if t.dc.openTxn == t {
		t.dc.openTxn = nil
	}
	if t.dc.state.Load() == t.inflight {
		t.dc.state.Store(t.inflight.prev)
	}
}

// dynamicChildCore is the core returned by [DynamicCore.With]. It delegates
// enablement and check to the shared transactional state but writes through
// the context-enriched wrapped core.
type dynamicChildCore struct {
	*DynamicCore
	core Core
}

func (c *dynamicChildCore) Check(ent Entry, ce *CheckedEntry) *CheckedEntry {
	return c.checkWith(ent, ce, c.core)
}

func (c *dynamicChildCore) With(fields []Field) Core {
	return &dynamicChildCore{
		DynamicCore: c.DynamicCore,
		core:        c.core.With(fields),
	}
}

// Write implements [Core] through the context-enriched wrapped core while
// enforcing the shared transactional sequence.
func (c *dynamicChildCore) Write(ent Entry, fields []Field) error {
	return c.writeWithSeq(c.committed().seq, c.core, ent, fields)
}

// checkedDynamicCore is the [Core] stored on a [CheckedEntry]. It carries the
// commit sequence captured at Check time, which lets Write reject entries that
// belong to a superseded or rolled-back commit.
type checkedDynamicCore struct {
	dc   *DynamicCore
	seq  uint64
	core Core
}

var _ Core = (*checkedDynamicCore)(nil)

func (c *checkedDynamicCore) Enabled(lvl Level) bool { return c.dc.Enabled(lvl) }

func (c *checkedDynamicCore) Check(ent Entry, ce *CheckedEntry) *CheckedEntry {
	return c.dc.Check(ent, ce)
}

func (c *checkedDynamicCore) With(fields []Field) Core { return c.core.With(fields) }

func (c *checkedDynamicCore) Write(ent Entry, fields []Field) error {
	return c.dc.writeWithSeq(c.seq, c.core, ent, fields)
}

func (c *checkedDynamicCore) Sync() error { return c.core.Sync() }
