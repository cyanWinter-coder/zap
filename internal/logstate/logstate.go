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

// Package logstate provides a versioned, closeable state machine that
// coordinates concurrent capture, observation, and reset of test log output.
//
// Operations follow a two-phase discipline: Begin stages an operation against
// the current state version, and Commit atomically applies it — but only if
// the version is still current. A staged operation that commits after a
// concurrent Reset or Close is rolled back instead: the committed state keeps
// its last valid contents, the state stops advancing for that operation, and
// a Failure describing the conflict is retained for inspection.
//
// Close prevents new operations from starting, waits for in-flight
// operations to finish safely, and is idempotent: repeated or concurrent
// Close calls all observe the single result of the first. Data that arrives
// after Close is rejected and cannot resurrect the state.
//
// The zero value of State is ready to use.
package logstate // import "go.uber.org/zap/internal/logstate"

import (
	"errors"
	"sync"
)

var (
	// ErrClosed is returned by operations attempted after the state has been
	// closed (or while a Close is in progress).
	ErrClosed = errors.New("logstate: operation on closed state")

	// ErrStale is returned when a staged operation commits after a
	// concurrent reset invalidated the version it was staged against.
	ErrStale = errors.New("logstate: staged operation conflicts with a concurrent reset")
)

// Failure describes an operation that was rejected or rolled back. It is the
// failure context retained by the state after a conflict.
type Failure struct {
	// Op is the name of the failed operation, as passed to Begin or Reset.
	Op string
	// StagedVersion is the state version the operation was staged against.
	StagedVersion uint64
	// CurrentVersion is the state version observed when the operation
	// failed.
	CurrentVersion uint64
	// Err is the cause of the failure (ErrStale or ErrClosed).
	Err error
}

// Token is a handle to an operation staged by Begin. It must be settled
// exactly once, by Commit or Rollback.
type Token struct {
	op      string
	epoch   uint64
	version uint64
	valid   bool
}

// State coordinates concurrent capture, observation, and reset against a
// single monotonically increasing version. The version advances only when a
// change is committed; staged (uncommitted) work is never visible to
// observers and never advances the version.
//
// A separate epoch identifies the current reset generation: staged
// operations remain committable while other operations commit, and are
// invalidated only by a Reset or Close.
//
// State must not be copied after first use.
type State struct {
	mu   sync.Mutex
	cond *sync.Cond // lazily initialized under mu; signals active/closed transitions

	version uint64
	epoch   uint64
	active  int // in-flight staged operations
	closing bool
	closed  bool

	failure   Failure
	hasFailed bool
}

// Begin stages an operation named op against the current epoch. It reports
// false if the state is closing or closed, in which case the caller must not
// proceed. Each successful Begin must be settled with exactly one call to
// Commit or Rollback.
func (s *State) Begin(op string) (Token, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.init()
	if s.closing || s.closed {
		return Token{}, false
	}
	s.active++
	return Token{op: op, epoch: s.epoch, version: s.version, valid: true}, true
}

// Commit atomically applies apply and advances the state version, provided
// no Reset or Close invalidated the epoch the token was staged in. If one
// did, the operation is rolled back instead: apply does not run, the
// committed state is left untouched, and a Failure recording the conflict is
// retained.
func (s *State) Commit(tok Token, apply func()) error {
	if !tok.valid {
		return ErrClosed
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.init()
	defer func() {
		s.active--
		s.cond.Broadcast()
	}()
	switch {
	case s.closed:
		return s.rollbackLocked(tok, ErrClosed)
	case tok.epoch != s.epoch:
		return s.rollbackLocked(tok, ErrStale)
	}
	if apply != nil {
		apply()
	}
	s.version++
	return nil
}

// Rollback abandons a staged operation without applying it and without
// recording a failure. Use it when the caller itself decides not to commit.
func (s *State) Rollback(tok Token) {
	if !tok.valid {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.init()
	s.active--
	s.cond.Broadcast()
}

// Reset commits a reset of the captured state: it starts a new epoch —
// invalidating any operations staged in earlier epochs — advances the
// version, and runs apply to clean up committed contents. Operations staged
// before the reset will be rolled back when they commit. Reset reports
// ErrClosed once the state is closing or closed.
func (s *State) Reset(op string, apply func()) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.init()
	if s.closing || s.closed {
		s.failure = Failure{Op: op, StagedVersion: s.version, CurrentVersion: s.version, Err: ErrClosed}
		s.hasFailed = true
		return ErrClosed
	}
	s.epoch++
	s.version++
	if apply != nil {
		apply()
	}
	return nil
}

// Close prevents new operations from starting and blocks until all
// in-flight operations have settled. Operations staged before Close are
// allowed to commit; operations attempted afterwards are rejected and cannot
// resurrect the state.
//
// Close is idempotent: the first call performs the shutdown, and repeated or
// concurrent calls observe that single result.
func (s *State) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.init()
	// A concurrent Close is in progress; wait for its result.
	for s.closing && !s.closed {
		s.cond.Wait()
	}
	if s.closed {
		return nil
	}
	s.closing = true
	for s.active > 0 {
		s.cond.Wait()
	}
	s.closed = true
	s.cond.Broadcast()
	return nil
}

// Version returns the current state version. It advances by one for every
// committed operation and every reset.
func (s *State) Version() uint64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.version
}

// Closed reports whether the state has been closed.
func (s *State) Closed() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.closed
}

// Failure returns the most recently recorded failure context, if any.
func (s *State) Failure() (Failure, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.failure, s.hasFailed
}

func (s *State) rollbackLocked(tok Token, err error) error {
	s.failure = Failure{
		Op:             tok.op,
		StagedVersion:  tok.version,
		CurrentVersion: s.version,
		Err:            err,
	}
	s.hasFailed = true
	return err
}

func (s *State) init() {
	if s.cond == nil {
		s.cond = sync.NewCond(&s.mu)
	}
}
