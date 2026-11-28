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
	"time"
)

const (
	_numLevels        = _maxLevel - _minLevel + 1
	_countersPerLevel = 4096
)

// counter holds the number of entries observed for a single (level, message)
// identity within one sampling window (epoch). It is only ever incremented;
// window resets are handled by swapping in a fresh counters table rather than
// mutating an existing one, so a reset can never interleave with concurrent
// increments and corrupt the count.
type counter struct {
	counter atomic.Uint64
}

// next atomically reserves and returns the next 1-based sequence number.
func (c *counter) next() uint64 {
	return c.counter.Add(1)
}

// counters is an immutable table of per-identity counters for a single epoch.
// A table is never reset in place. When its window elapses the sampler swaps in
// a brand-new epoch, leaving the old table intact for any in-flight entries
// that still reference it, so unfinished work in a superseded window cannot
// leak into the new window's counts.
type counters [_numLevels][_countersPerLevel]counter

func newCounters() *counters {
	return &counters{}
}

func (cs *counters) get(lvl Level, key string) *counter {
	i := lvl - _minLevel
	j := fnv32a(key) % _countersPerLevel
	return &cs[i][j]
}

// fnv32a, adapted from "hash/fnv", but without a []byte(string) alloc
func fnv32a(s string) uint32 {
	const (
		offset32 = 2166136261
		prime32  = 16777619
	)
	hash := uint32(offset32)
	for i := 0; i < len(s); i++ {
		hash ^= uint32(s[i])
		hash *= prime32
	}
	return hash
}

// SamplingDecision is a decision represented as a bit field made by sampler.
// More decisions may be added in the future.
type SamplingDecision uint32

const (
	// LogDropped indicates that the Sampler dropped a log entry.
	LogDropped SamplingDecision = 1 << iota
	// LogSampled indicates that the Sampler sampled a log entry.
	LogSampled
)

// optionFunc wraps a func so it satisfies the SamplerOption interface.
type optionFunc func(*sampler)

func (f optionFunc) apply(s *sampler) {
	f(s)
}

// SamplerOption configures a Sampler.
type SamplerOption interface {
	apply(*sampler)
}

// nopSamplingHook is the default hook used by sampler.
func nopSamplingHook(Entry, SamplingDecision) {}

// SamplerHook registers a function  which will be called when Sampler makes a
// decision.
//
// This hook may be used to get visibility into the performance of the sampler.
// For example, use it to track metrics of dropped versus sampled logs.
//
//	var dropped atomic.Int64
//	zapcore.SamplerHook(func(ent zapcore.Entry, dec zapcore.SamplingDecision) {
//	  if dec&zapcore.LogDropped > 0 {
//	    dropped.Inc()
//	  }
//	})
func SamplerHook(hook func(entry Entry, dec SamplingDecision)) SamplerOption {
	return optionFunc(func(s *sampler) {
		s.hook = hook
	})
}

// NewSamplerWithOptions creates a Core that samples incoming entries, which
// caps the CPU and I/O load of logging while attempting to preserve a
// representative subset of your logs.
//
// Zap samples by logging the first N entries with a given level and message
// each tick. If more Entries with the same level and message are seen during
// the same interval, every Mth message is logged and the rest are dropped.
//
// For example,
//
//	core = NewSamplerWithOptions(core, time.Second, 10, 5)
//
// This will log the first 10 log entries with the same level and message
// in a one second interval as-is. Following that, it will allow through
// every 5th log entry with the same level and message in that interval.
//
// If thereafter is zero, the Core will drop all log entries after the first N
// in that interval.
//
// Sampler can be configured to report sampling decisions with the SamplerHook
// option.
//
// Keep in mind that Zap's sampling implementation is optimized for speed over
// absolute precision; under load, each tick may be slightly over- or
// under-sampled.
func NewSamplerWithOptions(core Core, tick time.Duration, first, thereafter int, opts ...SamplerOption) Core {
	s := &sampler{
		Core:       core,
		tick:       tick,
		first:      uint64(first),
		thereafter: uint64(thereafter),
		hook:       nopSamplingHook,
		shared:     &samplerShared{},
	}
	s.shared.epoch.Store(newEpoch())
	for _, opt := range opts {
		opt.apply(s)
	}

	return s
}

// samplerKey identifies a request for lifecycle tracking. Entries with the
// same level and message are sampled against the same counter.
type samplerKey struct {
	level   Level
	message string
}

// inflightToken tracks one sampled entry from its decision in Check through
// its completion or cancellation. Each sampled Check gets its own token, so the
// rate-limiting counter advances for every entry independently.
//
// done is atomic: it is set when the entry is committed (written), cancelled,
// or invalidated (window reset or shutdown). A late commit observes it and
// becomes a no-op, so it can never rewrite an established terminal state or
// emit the same entry twice.
type inflightToken struct {
	key samplerKey
	ent Entry

	// epoch is the window the entry was decided in. A token always locks its
	// own epoch's registry, even after the sampler has rolled forward to a
	// newer one.
	epoch *epoch

	done atomic.Bool
}

// epoch is one immutable sampling window: a counter table plus the registry of
// sampled entries that have not yet reached a terminal state within it. The
// active epoch is published through an atomic pointer and replaced wholesale
// when the window elapses. A superseded epoch stays reachable through the
// tokens that captured it, while any later change to it is confined to the
// dead window and cannot affect the current one.
type epoch struct {
	// resetAt is the end of the window, measured in Unix nanos. It starts at
	// zero and is set once, atomically, by the first entry that lazily opens
	// the window; afterwards the epoch is never mutated and this value is safe
	// to read concurrently.
	resetAt atomic.Int64

	// counts is the immutable counter table for this window. Individual
	// counters are lock-free atomics.
	counts *counters

	// inflight guards the registry of unfinished sampled entries. The lock is
	// only taken on the rare sampled path and on rollover/shutdown, never on
	// the hot dropped path.
	inflightMu sync.Mutex
	inflight   map[samplerKey][]*inflightToken
}

func newEpoch() *epoch {
	return &epoch{
		counts:   newCounters(),
		inflight: make(map[samplerKey][]*inflightToken),
	}
}

// samplerShared holds the mutable state shared by a sampler and every Core
// derived from it via With. Indirection through a pointer means With only copies
// the pointer and never the (non-copyable) atomic values.
type samplerShared struct {
	// epoch is the currently active sampling window, replaced wholesale on
	// rollover.
	epoch atomic.Pointer[epoch]
	// closed rejects new work once set; entries already in flight may still
	// reach commit via their tokens.
	closed atomic.Bool
}

type sampler struct {
	Core

	tick              time.Duration
	first, thereafter uint64
	hook              func(Entry, SamplingDecision)

	shared *samplerShared
}

var (
	_ Core           = (*sampler)(nil)
	_ leveledEnabler = (*sampler)(nil)
)

// NewSampler creates a Core that samples incoming entries, which
// caps the CPU and I/O load of logging while attempting to preserve a
// representative subset of your logs.
//
// Zap samples by logging the first N entries with a given level and message
// each tick. If more Entries with the same level and message are seen during
// the same interval, every Mth message is logged and the rest are dropped.
//
// Keep in mind that zap's sampling implementation is optimized for speed over
// absolute precision; under load, each tick may be slightly over- or
// under-sampled.
//
// Deprecated: use NewSamplerWithOptions.
func NewSampler(core Core, tick time.Duration, first, thereafter int) Core {
	return NewSamplerWithOptions(core, tick, first, thereafter)
}

func (s *sampler) Level() Level {
	return LevelOf(s.Core)
}

func (s *sampler) With(fields []Field) Core {
	return &sampler{
		Core:       s.Core.With(fields),
		tick:       s.tick,
		first:      s.first,
		thereafter: s.thereafter,
		hook:       s.hook,
		shared:     s.shared,
	}
}

// commitCore wraps the wrapped Core for a single sampled entry. Its Write is
// what runs when the entry's lifecycle is committed: the sampler settles its
// observable state (the sampling hook) at that boundary and only then hands
// the entry off to the wrapped Core.
type commitCore struct {
	Core
	sampler *sampler
	token   *inflightToken
}

func (c *commitCore) Write(ent Entry, fields []Field) error {
	c.sampler.commit(c.token)
	return c.Core.Write(ent, fields)
}

func (s *sampler) Check(ent Entry, ce *CheckedEntry) *CheckedEntry {
	if !s.Enabled(ent.Level) {
		return ce
	}

	if ent.Level >= _minLevel && ent.Level <= _maxLevel {
		token, decision := s.reserve(ent)
		if decision == LogDropped {
			// A dropped entry reaches its terminal state here - it can never be
			// emitted - so the observable decision is reported at this boundary
			// without taking any lifecycle lock.
			s.hook(ent, LogDropped)
			return ce
		}
		return ce.AddCore(ent, &commitCore{Core: s.Core, sampler: s, token: token})
	}
	return s.Core.Check(ent, ce)
}

// decide applies the first/thereafter sampling rule to a 1-based sequence
// number.
func (s *sampler) decide(n uint64) SamplingDecision {
	if n > s.first && (s.thereafter == 0 || (n-s.first)%s.thereafter != 0) {
		return LogDropped
	}
	return LogSampled
}

// activeEpoch returns the current epoch, lazily opening the first window and
// rolling forward atomically when a window elapses. The hot path is
// lock-free: a losing CAS simply reloads the epoch that another goroutine
// installed and retries, so concurrent resets can never corrupt a counter
// table.
func (s *sampler) activeEpoch(tn int64) *epoch {
	for {
		e := s.shared.epoch.Load()

		if reset := e.resetAt.Load(); reset == 0 {
			// Lazily open the very first window in place, so the epoch object
			// captured at construction stays the active one. Only one goroutine
			// wins the CAS; losers fall through and observe the opened window.
			if e.resetAt.CompareAndSwap(0, tn+s.tick.Nanoseconds()) {
				return e
			}
			continue
		} else if tn < reset {
			return e
		}

		// The window has elapsed. Build the successor and publish it with a
		// CAS. On a lost race the successor installed by another goroutine
		// wins and ours is discarded unused.
		next := newEpoch()
		next.resetAt.Store(tn + s.tick.Nanoseconds())
		if s.shared.epoch.CompareAndSwap(e, next) {
			// Invalidate every unfinished reservation left in the expiring
			// window. The old epoch stays reachable via its tokens, but their
			// commits are now no-ops, so none of that unfinished work reaches
			// the new window.
			e.invalidate()
			return next
		}
	}
}

// reserve is the entry boundary of the sampler. It selects (or rolls forward)
// the window, counts the entry on a lock-free counter, applies the
// rate-limiting decision, and - when sampled - registers a lifecycle token.
//
// Every entry is counted independently so rate-limiting stays exact under
// concurrent duplicates. The returned token is non-nil only for a sampled
// entry; a dropped entry has no further lifecycle.
func (s *sampler) reserve(ent Entry) (*inflightToken, SamplingDecision) {
	// Once stopped, reject all new work. Entries already in flight may still
	// reach commit via their tokens.
	if s.shared.closed.Load() {
		return nil, LogDropped
	}

	tn := ent.Time.UnixNano()
	e := s.activeEpoch(tn)

	// Lock-free internal accounting that drives the decision. This is distinct
	// from the externally observable hook, which is only emitted at the commit
	// boundary below.
	n := e.counts.get(ent.Level, ent.Message).next()
	decision := s.decide(n)
	if decision == LogDropped {
		return nil, LogDropped
	}

	key := samplerKey{level: ent.Level, message: ent.Message}
	tok := &inflightToken{key: key, ent: ent, epoch: e}
	e.inflightMu.Lock()
	e.inflight[key] = append(e.inflight[key], tok)
	e.inflightMu.Unlock()
	return tok, LogSampled
}

// commit is the completion boundary of a sampled entry, invoked from its
// CheckedEntry's Write. The first commit wins; any late or duplicate commit
// observes the terminal state and becomes a no-op, so it cannot rewrite it or
// emit twice.
func (s *sampler) commit(tok *inflightToken) {
	if tok == nil || tok.done.Load() {
		return
	}

	e := tok.epoch
	e.inflightMu.Lock()
	if tok.done.Load() {
		e.inflightMu.Unlock()
		return
	}
	tok.done.Store(true)
	removeToken(e, tok)
	hook := s.hook
	ent := tok.ent
	e.inflightMu.Unlock()

	// Observable state is updated only after the entry's lifecycle is
	// committed and never while an inflight lock is held.
	hook(ent, LogSampled)
}

// cancel releases a sampled reservation whose CheckedEntry will never be
// written. It is safe on an already-committed or window-evicted token and safe
// to call repeatedly.
func (s *sampler) cancel(tok *inflightToken) {
	if tok == nil || tok.done.Load() {
		return
	}

	e := tok.epoch
	e.inflightMu.Lock()
	defer e.inflightMu.Unlock()
	if tok.done.Load() {
		return
	}
	tok.done.Store(true)
	removeToken(e, tok)
}

// removeToken deletes a single token from its identity's in-flight set and
// drops the set when it becomes empty. The caller must hold e.inflightMu. A
// token from a superseded epoch is absent from the active registry and simply
// has nothing to remove.
func removeToken(e *epoch, tok *inflightToken) {
	toks := e.inflight[tok.key]
	for i, cur := range toks {
		if cur != tok {
			continue
		}
		toks = append(toks[:i], toks[i+1:]...)
		if len(toks) == 0 {
			delete(e.inflight, tok.key)
		} else {
			e.inflight[tok.key] = toks
		}
		return
	}
}

// invalidate marks every unfinished reservation in the epoch terminal and
// clears its registry. Called once, by the goroutine that wins the rollover
// CAS; afterwards any commit against a token from this epoch is a no-op.
func (e *epoch) invalidate() {
	e.inflightMu.Lock()
	defer e.inflightMu.Unlock()
	for key, toks := range e.inflight {
		for _, tok := range toks {
			tok.done.Store(true)
		}
		delete(e.inflight, key)
	}
}

// close stops the sampler. Afterwards new entries are rejected while entries
// already in flight may still reach Write (their commits simply become
// no-ops). It is idempotent and leaves no goroutines or other resources
// behind, so it is safe to call repeatedly.
func (s *sampler) close() {
	if !s.shared.closed.CompareAndSwap(false, true) {
		return
	}
	s.shared.epoch.Load().invalidate()
}
