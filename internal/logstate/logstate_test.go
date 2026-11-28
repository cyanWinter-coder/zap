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

package logstate

import (
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCommitAdvancesVersion(t *testing.T) {
	var s State
	assert.Zero(t, s.Version(), "fresh state must start at version zero")

	var applied []string
	for i, op := range []string{"first", "second"} {
		tok, ok := s.Begin(op)
		require.True(t, ok, "Begin must succeed on an open state")
		require.NoError(t, s.Commit(tok, func() {
			applied = append(applied, op)
		}))
		assert.Equal(t, uint64(i+1), s.Version(), "each commit must advance the version by one")
	}
	assert.Equal(t, []string{"first", "second"}, applied)
}

func TestStagedWorkInvisibleBeforeCommit(t *testing.T) {
	var s State

	committed := false
	tok, ok := s.Begin("write")
	require.True(t, ok)

	// The staged operation has not committed: the version must not have
	// advanced and nothing may be visible yet.
	assert.Zero(t, s.Version(), "staged operation must not advance the version")
	assert.False(t, committed, "staged operation must not be visible before commit")

	require.NoError(t, s.Commit(tok, func() { committed = true }))
	assert.True(t, committed)
	assert.Equal(t, uint64(1), s.Version())
}

func TestConcurrentCommitsDoNotConflict(t *testing.T) {
	var s State

	// Operations staged in the same epoch must all commit: only a reset or
	// close invalidates staged work, never another commit.
	first, ok := s.Begin("first")
	require.True(t, ok)
	second, ok := s.Begin("second")
	require.True(t, ok)

	require.NoError(t, s.Commit(first, func() {}))
	require.NoError(t, s.Commit(second, func() {}))
	assert.Equal(t, uint64(2), s.Version())
}

func TestResetRollsBackStagedCommit(t *testing.T) {
	var s State

	tok, ok := s.Begin("write")
	require.True(t, ok)

	var cleaned bool
	require.NoError(t, s.Reset("reset", func() { cleaned = true }))
	assert.True(t, cleaned, "reset must run its cleanup")
	assert.Equal(t, uint64(1), s.Version(), "reset must advance the version")

	// The write staged before the reset now conflicts with it: it must be
	// rolled back, must not apply, and must not advance the state.
	applied := false
	err := s.Commit(tok, func() { applied = true })
	assert.ErrorIs(t, err, ErrStale)
	assert.False(t, applied, "rolled-back operation must not apply")
	assert.Equal(t, uint64(1), s.Version(), "rolled-back operation must not advance the version")

	failure, ok := s.Failure()
	require.True(t, ok, "conflict must retain failure context")
	assert.Equal(t, "write", failure.Op)
	assert.Equal(t, uint64(0), failure.StagedVersion)
	assert.Equal(t, uint64(1), failure.CurrentVersion)
	assert.ErrorIs(t, failure.Err, ErrStale)
}

func TestRollbackSettlesStagedOperation(t *testing.T) {
	var s State

	tok, ok := s.Begin("write")
	require.True(t, ok)
	s.Rollback(tok)

	// The rolled-back operation must not block Close.
	require.NoError(t, s.Close())
	assert.True(t, s.Closed())
}

func TestCloseBlocksNewOperations(t *testing.T) {
	var s State
	require.NoError(t, s.Close())

	_, ok := s.Begin("write")
	assert.False(t, ok, "Begin must be rejected after Close")

	assert.ErrorIs(t, s.Reset("reset", func() {
		t.Error("reset cleanup must not run after Close")
	}), ErrClosed)

	failure, ok := s.Failure()
	require.True(t, ok, "rejected reset must retain failure context")
	assert.Equal(t, "reset", failure.Op)
	assert.ErrorIs(t, failure.Err, ErrClosed)
}

func TestCloseWaitsForInflightOperation(t *testing.T) {
	var s State

	tok, ok := s.Begin("write")
	require.True(t, ok)

	closed := make(chan struct{})
	go func() {
		require.NoError(t, s.Close())
		close(closed)
	}()

	select {
	case <-closed:
		t.Fatal("Close returned while an operation was still in flight")
	case <-time.After(50 * time.Millisecond):
	}

	// The operation staged before Close is allowed to commit.
	require.NoError(t, s.Commit(tok, func() {}))

	select {
	case <-closed:
	case <-time.After(5 * time.Second):
		t.Fatal("Close did not return after the in-flight operation settled")
	}
	assert.Equal(t, uint64(1), s.Version(), "in-flight commit must still advance the version")
}

func TestCloseIdempotent(t *testing.T) {
	var s State

	const closers = 8
	var wg sync.WaitGroup
	errs := make([]error, closers)
	for i := 0; i < closers; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			errs[i] = s.Close()
		}(i)
	}
	wg.Wait()

	for _, err := range errs {
		assert.NoError(t, err, "every Close call must observe the single result")
	}
	assert.NoError(t, s.Close(), "repeated Close must return the same result")
	assert.True(t, s.Closed())
}

func TestLateDataCannotResurrectClosedState(t *testing.T) {
	var s State

	tok, ok := s.Begin("write")
	require.True(t, ok)
	require.NoError(t, s.Commit(tok, func() {}))
	require.NoError(t, s.Close())

	version := s.Version()
	_, ok = s.Begin("late write")
	assert.False(t, ok, "late data must be rejected after Close")
	assert.Equal(t, version, s.Version(), "late data must not advance the state")
}

func TestConcurrentUse(t *testing.T) {
	var s State

	var mu sync.Mutex
	commits := 0

	const workers = 16
	const opsPerWorker = 100

	var writers, resetter sync.WaitGroup
	writers.Add(workers)
	for i := 0; i < workers; i++ {
		go func() {
			defer writers.Done()
			for j := 0; j < opsPerWorker; j++ {
				tok, ok := s.Begin("write")
				if !ok {
					continue
				}
				_ = s.Commit(tok, func() {
					mu.Lock()
					commits++
					mu.Unlock()
				})
			}
		}()
	}

	// All resets complete before Close begins, so every one of them commits.
	resetter.Add(1)
	go func() {
		defer resetter.Done()
		for j := 0; j < opsPerWorker; j++ {
			_ = s.Reset("reset", func() {})
		}
	}()

	writers.Wait()
	resetter.Wait()
	require.NoError(t, s.Close())

	assert.True(t, s.Closed())
	mu.Lock()
	defer mu.Unlock()
	assert.Equal(t, uint64(commits+opsPerWorker), s.Version(),
		"version must equal committed writes plus committed resets")
}
