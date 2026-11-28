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
	"sync"
)

// This file implements a recoverable, generation-based state machine for the
// field -> encode -> sink pipeline. It exists for rolling upgrades that
// change the structured field format: the JSON encoder, the console encoder,
// and field encoding must move to the new format as one atomic unit (one
// generation), in-flight output produced by an older generation must never
// reach the sink, and observing a mix of old and new field types in a single
// entry must roll the pipeline back to the most recent safe point.
//
// The state machine has four states. Every transition ("state publication")
// happens under the pipeline mutex and has exactly one triggering condition:
//
//	PipelineIdle -> PipelinePreparing
//	    Switch accepted a target generation greater than the committed
//	    generation and no other switch is in flight.
//	PipelinePreparing -> PipelineCommitting
//	    The build subtask returned a complete EncoderSet (JSON, Console, and
//	    field encoding all present) and neither the caller's context nor
//	    Close cancelled the switch.
//	PipelineCommitting -> PipelineIdle
//	    The new generation was published: it becomes the committed
//	    generation, the previous committed set is retained as the safe
//	    point, and commit listeners fire exactly once for this generation.
//	PipelinePreparing -> PipelineRollingBack
//	    The build subtask failed, its context was cancelled, or Close was
//	    called while the switch was in flight.
//	PipelineIdle -> PipelineRollingBack
//	    A write observed an entry mixing fields from old and new
//	    generations (ErrMixedFieldGenerations).
//	PipelineRollingBack -> PipelineIdle
//	    The safe-point set was restored as current, every discarded set was
//	    released, and rollback listeners fired exactly once for the
//	    discarded generation.
//
// All operations are idempotent: repeating or retrying Switch, a commit, a
// rollback, or Close never accumulates duplicate notifications, callbacks,
// or resource releases.

var (
	// ErrMixedFieldGenerations is the failure boundary of the pipeline: a
	// single log entry carried fields stamped with different generations,
	// i.e. old and new field types were mixed. Observing it rolls the
	// pipeline back to the most recent safe point.
	ErrMixedFieldGenerations = errors.New("zapcore: entry mixes fields from old and new generations")

	// ErrStaleGeneration is returned when output produced by a generation
	// older than the committed generation attempts to commit. Stale
	// responses never reach the sink; callers should re-stamp their fields
	// at the current generation and retry.
	ErrStaleGeneration = errors.New("zapcore: stale generation cannot commit")

	// ErrPipelineClosed is returned by every operation after Close.
	ErrPipelineClosed = errors.New("zapcore: generation pipeline is closed")

	// ErrSwitchInFlight is returned when a switch to a different generation
	// is requested while another switch is still in flight. Retrying the
	// in-flight generation joins it instead of failing.
	ErrSwitchInFlight = errors.New("zapcore: a switch to a different generation is already in flight")
)

// PipelineState is a state of the generation state machine.
type PipelineState int32

const (
	// PipelineIdle is the stable state: writes encode and commit at the
	// committed generation.
	PipelineIdle PipelineState = iota
	// PipelinePreparing means the next generation's EncoderSet is being
	// built; writes continue at the committed generation.
	PipelinePreparing
	// PipelineCommitting means the next generation passed validation and is
	// being published.
	PipelineCommitting
	// PipelineRollingBack means the pipeline is reverting to the most
	// recent safe point and releasing temporary resources.
	PipelineRollingBack
)

// String returns a human-readable name for the state.
func (s PipelineState) String() string {
	switch s {
	case PipelineIdle:
		return "idle"
	case PipelinePreparing:
		return "preparing"
	case PipelineCommitting:
		return "committing"
	case PipelineRollingBack:
		return "rolling-back"
	default:
		return "unknown"
	}
}

// A StampedField is a Field captured at a specific pipeline generation.
// Fields must be stamped via GenerationPipeline.Stamp at capture time; an
// entry whose fields carry different generations is rejected with
// ErrMixedFieldGenerations.
type StampedField struct {
	Field
	Generation uint64
}

// A FieldEncoderFunc stamps structured fields with the generation active at
// capture time. Implementations may also reshape fields for their
// generation (renaming keys, changing representations) so that a rolling
// upgrade can alter the field format. A nil FieldEncoderFunc behaves like
// IdentityFieldEncoder.
type FieldEncoderFunc func(gen uint64, fields []Field) []StampedField

// IdentityFieldEncoder stamps fields without modifying them.
func IdentityFieldEncoder(gen uint64, fields []Field) []StampedField {
	out := make([]StampedField, len(fields))
	for i, f := range fields {
		out[i] = StampedField{Field: f, Generation: gen}
	}
	return out
}

// An EncoderSet bundles the encoders that must switch field formats
// atomically: the JSON encoder, the console encoder, and the field encoder.
// All three share the generation of the set; the pipeline never publishes
// them independently.
type EncoderSet struct {
	// JSON and Console are the entry encoders for this generation. Both are
	// required.
	JSON    Encoder
	Console Encoder
	// Fields stamps fields at capture time. Nil means IdentityFieldEncoder.
	Fields FieldEncoderFunc
	// Release, if non-nil, frees temporary resources held by this set
	// (cloned encoders, buffers, file handles). The pipeline calls it
	// exactly once when the set is discarded: on rollback, on replacement
	// by a newer safe point, on a failed or cancelled switch, or on Close.
	Release func()
}

func (s EncoderSet) validate() error {
	if s.JSON == nil || s.Console == nil {
		return errors.New("zapcore: EncoderSet requires both JSON and Console encoders")
	}
	return nil
}

func (s EncoderSet) fieldEncoder() FieldEncoderFunc {
	if s.Fields == nil {
		return IdentityFieldEncoder
	}
	return s.Fields
}

// release frees the set's temporary resources at most once.
func (s EncoderSet) release() {
	if s.Release != nil {
		s.Release()
	}
}

// stagedSet couples an EncoderSet with its generation.
type stagedSet struct {
	gen uint64
	set EncoderSet
}

// switchOp tracks one in-flight generation switch so that duplicate and
// concurrent requests for the same generation join a single execution.
type switchOp struct {
	gen  uint64
	done chan struct{}
	err  error
}

// PipelineOption configures a GenerationPipeline.
type PipelineOption interface {
	applyPipeline(*GenerationPipeline)
}

type pipelineOptionFunc func(*GenerationPipeline)

func (f pipelineOptionFunc) applyPipeline(p *GenerationPipeline) { f(p) }

// WithCommitListener registers fn to run exactly once per committed
// generation, after the generation is published. Retried or duplicate
// switches to an already-committed generation do not re-fire it.
func WithCommitListener(fn func(gen uint64)) PipelineOption {
	return pipelineOptionFunc(func(p *GenerationPipeline) {
		p.onCommit = append(p.onCommit, fn)
	})
}

// WithRollbackListener registers fn to run exactly once per rolled-back
// generation, after the safe point is restored.
func WithRollbackListener(fn func(gen uint64, cause error)) PipelineOption {
	return pipelineOptionFunc(func(p *GenerationPipeline) {
		p.onRollback = append(p.onRollback, fn)
	})
}

// WithTransitionListener registers fn to observe every state publication,
// in order, as (from, to, generation). Listeners run outside the pipeline
// lock and must not call back into the pipeline from another goroutine's
// in-flight operation.
func WithTransitionListener(fn func(from, to PipelineState, gen uint64)) PipelineOption {
	return pipelineOptionFunc(func(p *GenerationPipeline) {
		p.onTransition = append(p.onTransition, fn)
	})
}

// A GenerationPipeline coordinates the field -> encode -> sink path across
// rolling upgrades of the structured field format. It is safe for
// concurrent use.
//
// The pipeline is purely additive: it wraps existing Encoder and
// WriteSyncer implementations and does not change the behavior of Core,
// EncoderConfig, or Config.
type GenerationPipeline struct {
	sink WriteSyncer

	rootCtx    context.Context
	cancelRoot context.CancelFunc

	mu        sync.Mutex
	state     PipelineState
	current   stagedSet
	safePoint *stagedSet
	inflight  *switchOp
	closed    bool

	onCommit     []func(gen uint64)
	onRollback   []func(gen uint64, cause error)
	onTransition []func(from, to PipelineState, gen uint64)

	// Generations already notified, so retries never duplicate callbacks.
	notifiedCommit   uint64
	notifiedRollback uint64

	// events holds observer callbacks queued under mu; they run after the
	// lock is released, in publication order.
	events []func()

	wg sync.WaitGroup // tracks in-flight switch subtasks for Close
}

// NewGenerationPipeline builds a pipeline that commits to sink, starting at
// the given generation with the given initial encoder set. The initial set
// is the first safe point. The sink is not owned by the pipeline; callers
// remain responsible for syncing and closing it.
func NewGenerationPipeline(gen uint64, initial EncoderSet, sink WriteSyncer, opts ...PipelineOption) (*GenerationPipeline, error) {
	if err := initial.validate(); err != nil {
		return nil, err
	}
	if sink == nil {
		return nil, errors.New("zapcore: GenerationPipeline requires a sink")
	}
	ctx, cancel := context.WithCancel(context.Background())
	p := &GenerationPipeline{
		sink:           sink,
		rootCtx:        ctx,
		cancelRoot:     cancel,
		current:        stagedSet{gen: gen, set: initial},
		notifiedCommit: gen,
	}
	for _, opt := range opts {
		opt.applyPipeline(p)
	}
	return p, nil
}

// State reports the current state of the state machine.
func (p *GenerationPipeline) State() PipelineState {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.state
}

// Generation reports the committed generation.
func (p *GenerationPipeline) Generation() uint64 {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.current.gen
}

// Stamp captures fields at the committed generation, using the current
// generation's field encoder. Fields for one log entry should be stamped
// together, as close to the log site as practical.
func (p *GenerationPipeline) Stamp(fields []Field) ([]StampedField, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return nil, ErrPipelineClosed
	}
	return p.current.set.fieldEncoder()(p.current.gen, fields), nil
}

// Switch atomically advances the pipeline to gen by building a new
// EncoderSet. The build subtask receives a context that is cancelled when
// the caller's context is cancelled or Close is called, so cancellation
// propagates to every stage it prepares.
//
// Switch is idempotent: a target at or below the committed generation is a
// no-op, and concurrent or repeated switches to the same generation join
// the in-flight execution — build runs once, listeners fire once.
//
// On any failure the pipeline rolls back to the most recent safe point and
// releases the candidate set's temporary resources.
func (p *GenerationPipeline) Switch(ctx context.Context, gen uint64, build func(ctx context.Context, gen uint64) (EncoderSet, error)) error {
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return ErrPipelineClosed
	}
	if gen <= p.current.gen {
		// Already at or past the target: retry of a completed switch.
		p.mu.Unlock()
		return nil
	}
	if p.inflight != nil {
		op := p.inflight
		p.mu.Unlock()
		if op.gen != gen {
			return ErrSwitchInFlight
		}
		// Join the in-flight switch to the same generation.
		select {
		case <-op.done:
			return op.err
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	op := &switchOp{gen: gen, done: make(chan struct{})}
	p.inflight = op
	p.transitionLocked(PipelinePreparing)
	p.wg.Add(1)
	p.mu.Unlock()
	defer p.wg.Done()

	// Cancellation from the caller and from Close both reach the subtask.
	switchCtx, cancel := context.WithCancel(p.rootCtx)
	defer cancel()
	watcherDone := make(chan struct{})
	defer close(watcherDone)
	go func() {
		select {
		case <-ctx.Done():
			cancel()
		case <-watcherDone:
		}
	}()

	set, err := build(switchCtx, gen)
	if err == nil {
		err = set.validate()
	}
	if cerr := switchCtx.Err(); err == nil && cerr != nil {
		err = cerr
	}

	p.mu.Lock()
	defer p.mu.Unlock()
	defer p.drainEventsLocked()
	if err != nil {
		// Failed or cancelled: roll back to the safe point. Nothing was
		// committed, so the safe point is still the current set; the
		// candidate's temporary resources are released.
		p.transitionLocked(PipelineRollingBack)
		set.release()
		p.transitionLocked(PipelineIdle)
		p.finishSwitchLocked(op, err)
		return err
	}
	if p.closed {
		// Close won the race while the set was being built.
		p.transitionLocked(PipelineRollingBack)
		set.release()
		p.transitionLocked(PipelineIdle)
		p.finishSwitchLocked(op, ErrPipelineClosed)
		return ErrPipelineClosed
	}

	p.transitionLocked(PipelineCommitting)
	retired := p.current
	oldSafe := p.safePoint
	p.safePoint = &retired
	p.current = stagedSet{gen: gen, set: set}
	if oldSafe != nil {
		// The safe point advanced; the generation before it is no longer
		// a restore target.
		oldSafe.set.release()
	}
	if gen > p.notifiedCommit {
		p.notifiedCommit = gen
		for _, fn := range p.onCommit {
			fn, g := fn, gen
			p.events = append(p.events, func() { fn(g) })
		}
	}
	p.transitionLocked(PipelineIdle)
	p.finishSwitchLocked(op, nil)
	return nil
}

// WriteEntry encodes one entry at the generation its fields were stamped
// with and commits it to the sink.
//
// An entry mixing fields from different generations fails with
// ErrMixedFieldGenerations and rolls the pipeline back to the most recent
// safe point. An entry stamped by a generation other than the committed
// one fails with ErrStaleGeneration and never reaches the sink; callers may
// re-stamp and retry — the retry commits at the new generation without
// duplicating any pipeline notification.
func (p *GenerationPipeline) WriteEntry(ent Entry, fields []StampedField, console bool) error {
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return ErrPipelineClosed
	}
	cur := p.current
	p.mu.Unlock()

	if len(fields) > 0 {
		gen := fields[0].Generation
		for _, f := range fields[1:] {
			if f.Generation != gen {
				// Failure boundary: mixed old and new field types.
				p.rollback(cur.gen, ErrMixedFieldGenerations)
				return ErrMixedFieldGenerations
			}
		}
		if gen != cur.gen {
			return ErrStaleGeneration
		}
	}

	raw := make([]Field, len(fields))
	for i, f := range fields {
		raw[i] = f.Field
	}
	enc := cur.set.JSON
	if console {
		enc = cur.set.Console
	}
	buf, err := enc.EncodeEntry(ent, raw)
	if err != nil {
		return err
	}

	// Commit point: re-validate the generation under the lock so output
	// from a generation that was retired while we encoded cannot commit.
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		buf.Free()
		return ErrPipelineClosed
	}
	if p.current.gen != cur.gen {
		p.mu.Unlock()
		buf.Free()
		return ErrStaleGeneration
	}
	_, err = p.sink.Write(buf.Bytes())
	p.mu.Unlock()
	buf.Free()
	if err != nil {
		return err
	}
	if ent.Level > ErrorLevel {
		// Mirror ioCore: sync on entries that may precede a crash.
		_ = p.sink.Sync()
	}
	return nil
}

// Sync flushes the sink.
func (p *GenerationPipeline) Sync() error {
	return p.sink.Sync()
}

// rollback restores the most recent safe point after a failure at gen. It
// is idempotent: only a failure at the still-committed generation acts, and
// listeners fire at most once per rolled-back generation, so concurrent or
// repeated triggers do not accumulate notifications.
func (p *GenerationPipeline) rollback(gen uint64, cause error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	defer p.drainEventsLocked()
	if p.closed || gen != p.current.gen {
		return
	}
	p.transitionLocked(PipelineRollingBack)
	if p.safePoint != nil {
		discarded := p.current
		p.current = *p.safePoint
		p.safePoint = nil
		discarded.set.release()
	}
	if gen > p.notifiedRollback {
		p.notifiedRollback = gen
		for _, fn := range p.onRollback {
			fn, g, c := fn, gen, cause
			p.events = append(p.events, func() { fn(g, c) })
		}
	}
	p.transitionLocked(PipelineIdle)
}

// Close cancels every in-flight switch subtask, waits for them to finish,
// and releases all remaining temporary resources. It is idempotent and
// does not close or sync the sink.
func (p *GenerationPipeline) Close() error {
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return nil
	}
	p.closed = true
	p.cancelRoot()
	p.mu.Unlock()

	// Wait for in-flight switch subtasks outside the lock; they need the
	// lock to finish.
	p.wg.Wait()

	p.mu.Lock()
	p.current.set.release()
	if p.safePoint != nil {
		p.safePoint.set.release()
		p.safePoint = nil
	}
	p.mu.Unlock()
	p.drainEvents()
	return nil
}

// transitionLocked publishes a state transition. Callers must hold mu.
func (p *GenerationPipeline) transitionLocked(to PipelineState) {
	from := p.state
	if from == to {
		return
	}
	p.state = to
	for _, fn := range p.onTransition {
		fn, f, t, g := fn, from, to, p.current.gen
		p.events = append(p.events, func() { fn(f, t, g) })
	}
}

// finishSwitchLocked completes the in-flight switch and wakes joiners.
// Callers must hold mu.
func (p *GenerationPipeline) finishSwitchLocked(op *switchOp, err error) {
	op.err = err
	close(op.done)
	p.inflight = nil
}

// drainEventsLocked runs queued observer callbacks. Callers must hold mu;
// the lock is released while callbacks run and re-acquired before return.
func (p *GenerationPipeline) drainEventsLocked() {
	events := p.events
	p.events = nil
	if len(events) == 0 {
		return
	}
	p.mu.Unlock()
	for _, ev := range events {
		ev()
	}
	p.mu.Lock()
}

// drainEvents runs queued observer callbacks without holding the lock.
func (p *GenerationPipeline) drainEvents() {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.drainEventsLocked()
}
