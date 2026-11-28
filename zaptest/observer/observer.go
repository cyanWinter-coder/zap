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

// Package observer provides a zapcore.Core that keeps an in-memory,
// encoding-agnostic representation of log entries. It's useful for
// applications that want to unit test their log output without tying their
// tests to a particular output encoding.
package observer // import "go.uber.org/zap/zaptest/observer"

import (
	"strings"
	"sync"
	"time"

	"go.uber.org/zap/internal"
	"go.uber.org/zap/internal/logstate"
	"go.uber.org/zap/zapcore"
)

// Failure describes an operation that was rejected or rolled back because it
// conflicted with a concurrent reset or close. It is an alias of
// logstate.Failure.
type Failure = logstate.Failure

// ObservedLogs is a concurrency-safe, ordered collection of observed logs.
//
// Writes, observations, and resets are coordinated by a single versioned
// state shared with the Core that captures them: a write is staged and then
// committed atomically, and only committed entries are ever visible through
// the read methods. A write that races with a reset (TakeAll or Reset) or
// with Close is rolled back — the collection keeps its last valid contents
// and the conflict is recorded as a Failure.
type ObservedLogs struct {
	mu    sync.RWMutex
	logs  []LoggedEntry
	state logstate.State
}

// Len returns the number of items in the collection.
func (o *ObservedLogs) Len() int {
	o.mu.RLock()
	n := len(o.logs)
	o.mu.RUnlock()
	return n
}

// All returns a copy of all the observed logs.
func (o *ObservedLogs) All() []LoggedEntry {
	o.mu.RLock()
	ret := make([]LoggedEntry, len(o.logs))
	copy(ret, o.logs)
	o.mu.RUnlock()
	return ret
}

// TakeAll returns a copy of all the observed logs, and truncates the observed
// slice.
//
// TakeAll is a reset: it advances the state version, so a concurrent write
// staged before it is rolled back rather than committed into the freshly
// truncated collection. After Close, TakeAll is rejected and returns nil.
func (o *ObservedLogs) TakeAll() []LoggedEntry {
	var ret []LoggedEntry
	_ = o.state.Reset("TakeAll", func() {
		o.mu.Lock()
		defer o.mu.Unlock()
		ret = o.logs
		o.logs = nil
	})
	return ret
}

// Reset discards all observed logs without returning them and advances the
// state version, invalidating any writes staged concurrently. It reports an
// error if the collection has been closed.
func (o *ObservedLogs) Reset() error {
	return o.state.Reset("Reset", func() {
		o.mu.Lock()
		defer o.mu.Unlock()
		o.logs = nil
	})
}

// Close shuts the collection down: it blocks new writes and resets, then
// waits for in-flight writes to settle. Reads (All, Len, and the filters)
// remain available afterwards and keep returning the last committed contents;
// writes attempted after Close are rejected and cannot resurrect the
// collection.
//
// Close is idempotent: repeated and concurrent calls all observe the single
// result of the first.
func (o *ObservedLogs) Close() error {
	return o.state.Close()
}

// Version returns the current state version of the collection. The version
// advances by one for every committed write and every reset, and is shared by
// the Core and all ObservedLogs derived from the same call to New.
func (o *ObservedLogs) Version() uint64 {
	return o.state.Version()
}

// Failure returns the failure context of the most recent operation that was
// rejected or rolled back — for example a write that lost the race against a
// concurrent reset. The second return value reports whether any failure has
// been recorded.
func (o *ObservedLogs) Failure() (Failure, bool) {
	return o.state.Failure()
}

// AllUntimed returns a copy of all the observed logs, but overwrites the
// observed timestamps with time.Time's zero value. This is useful when making
// assertions in tests.
func (o *ObservedLogs) AllUntimed() []LoggedEntry {
	ret := o.All()
	for i := range ret {
		ret[i].Time = time.Time{}
	}
	return ret
}

// FilterLevelExact filters entries to those logged at exactly the given level.
func (o *ObservedLogs) FilterLevelExact(level zapcore.Level) *ObservedLogs {
	return o.Filter(func(e LoggedEntry) bool {
		return e.Level == level
	})
}

// FilterMessage filters entries to those that have the specified message.
func (o *ObservedLogs) FilterMessage(msg string) *ObservedLogs {
	return o.Filter(func(e LoggedEntry) bool {
		return e.Message == msg
	})
}

// FilterLoggerName filters entries to those logged through logger with the specified logger name.
func (o *ObservedLogs) FilterLoggerName(name string) *ObservedLogs {
	return o.Filter(func(e LoggedEntry) bool {
		return e.LoggerName == name
	})
}

// FilterMessageSnippet filters entries to those that have a message containing the specified snippet.
func (o *ObservedLogs) FilterMessageSnippet(snippet string) *ObservedLogs {
	return o.Filter(func(e LoggedEntry) bool {
		return strings.Contains(e.Message, snippet)
	})
}

// FilterField filters entries to those that have the specified field.
func (o *ObservedLogs) FilterField(field zapcore.Field) *ObservedLogs {
	return o.Filter(func(e LoggedEntry) bool {
		for _, ctxField := range e.Context {
			if ctxField.Equals(field) {
				return true
			}
		}
		return false
	})
}

// FilterFieldKey filters entries to those that have the specified key.
func (o *ObservedLogs) FilterFieldKey(key string) *ObservedLogs {
	return o.Filter(func(e LoggedEntry) bool {
		for _, ctxField := range e.Context {
			if ctxField.Key == key {
				return true
			}
		}
		return false
	})
}

// Filter returns a copy of this ObservedLogs containing only those entries
// for which the provided function returns true.
func (o *ObservedLogs) Filter(keep func(LoggedEntry) bool) *ObservedLogs {
	o.mu.RLock()
	defer o.mu.RUnlock()

	var filtered []LoggedEntry
	for _, entry := range o.logs {
		if keep(entry) {
			filtered = append(filtered, entry)
		}
	}
	return &ObservedLogs{logs: filtered}
}

func (o *ObservedLogs) add(log LoggedEntry) error {
	tok, ok := o.state.Begin("Write")
	if !ok {
		return logstate.ErrClosed
	}
	return o.state.Commit(tok, func() {
		o.mu.Lock()
		defer o.mu.Unlock()
		o.logs = append(o.logs, log)
	})
}

// New creates a new Core that buffers logs in memory (without any encoding).
// It's particularly useful in tests.
func New(enab zapcore.LevelEnabler) (zapcore.Core, *ObservedLogs) {
	ol := &ObservedLogs{}
	return &contextObserver{
		LevelEnabler: enab,
		logs:         ol,
	}, ol
}

type contextObserver struct {
	zapcore.LevelEnabler
	logs    *ObservedLogs
	context []zapcore.Field
}

var (
	_ zapcore.Core            = (*contextObserver)(nil)
	_ internal.LeveledEnabler = (*contextObserver)(nil)
)

func (co *contextObserver) Level() zapcore.Level {
	return zapcore.LevelOf(co.LevelEnabler)
}

func (co *contextObserver) Check(ent zapcore.Entry, ce *zapcore.CheckedEntry) *zapcore.CheckedEntry {
	if co.Enabled(ent.Level) {
		return ce.AddCore(ent, co)
	}
	return ce
}

func (co *contextObserver) With(fields []zapcore.Field) zapcore.Core {
	return &contextObserver{
		LevelEnabler: co.LevelEnabler,
		logs:         co.logs,
		context:      append(co.context[:len(co.context):len(co.context)], fields...),
	}
}

func (co *contextObserver) Write(ent zapcore.Entry, fields []zapcore.Field) error {
	all := make([]zapcore.Field, 0, len(fields)+len(co.context))
	all = append(all, co.context...)
	all = append(all, fields...)
	return co.logs.add(LoggedEntry{ent, all})
}

func (co *contextObserver) Sync() error {
	return nil
}
