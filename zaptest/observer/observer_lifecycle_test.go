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

package observer_test

import (
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"go.uber.org/zap"
	"go.uber.org/zap/internal/logstate"
	"go.uber.org/zap/zapcore"

	//revive:disable:dot-imports
	. "go.uber.org/zap/zaptest/observer"
)

func TestObserverVersionSharedAcrossCores(t *testing.T) {
	core, logs := New(zap.InfoLevel)
	assert.Zero(t, logs.Version(), "fresh observer must start at version zero")

	// Cores derived via With share the same state version as the observer
	// and the collection.
	derived := core.With([]zapcore.Field{zap.String("k", "v")})
	ent := zapcore.Entry{Level: zap.InfoLevel, Message: "hello"}

	require.NoError(t, core.Write(ent, nil))
	assert.Equal(t, uint64(1), logs.Version(), "each committed write must advance the shared version")

	require.NoError(t, derived.Write(ent, nil))
	assert.Equal(t, uint64(2), logs.Version(), "writes through derived cores must advance the same version")
	assert.Equal(t, 2, logs.Len())
}

func TestObserverReset(t *testing.T) {
	core, logs := New(zap.InfoLevel)
	ent := zapcore.Entry{Level: zap.InfoLevel, Message: "hello"}

	require.NoError(t, core.Write(ent, nil))
	require.Equal(t, 1, logs.Len())

	require.NoError(t, logs.Reset())
	assertEmpty(t, logs)
	assert.Equal(t, uint64(2), logs.Version(), "reset must advance the version on top of the write")

	// The collection keeps working after a reset.
	require.NoError(t, core.Write(ent, nil))
	assert.Equal(t, 1, logs.Len())
}

func TestObserverClose(t *testing.T) {
	core, logs := New(zap.InfoLevel)
	ent := zapcore.Entry{Level: zap.InfoLevel, Message: "hello"}

	require.NoError(t, core.Write(ent, nil))
	require.NoError(t, logs.Close())

	// Close blocks new operations: writes are rejected and cannot resurrect
	// the collection.
	err := core.Write(ent, nil)
	assert.ErrorIs(t, err, logstate.ErrClosed, "write after Close must be rejected")
	assert.ErrorIs(t, logs.Reset(), logstate.ErrClosed, "reset after Close must be rejected")
	assert.Nil(t, logs.TakeAll(), "TakeAll after Close must be rejected")

	// The last valid result remains observable after Close.
	assert.Equal(t, 1, logs.Len())
	assert.Equal(t, "hello", logs.All()[0].Message)

	version := logs.Version()
	assert.Equal(t, uint64(1), version, "rejected operations must not advance the version")

	// Close is idempotent: repeated calls observe the single result.
	require.NoError(t, logs.Close())
	assert.Equal(t, version, logs.Version())
}

func TestObserverTakeAllResetsVersion(t *testing.T) {
	core, logs := New(zap.InfoLevel)
	ent := zapcore.Entry{Level: zap.InfoLevel, Message: "hello"}

	require.NoError(t, core.Write(ent, nil))
	taken := logs.TakeAll()
	require.Len(t, taken, 1)
	assertEmpty(t, logs)
	assert.Equal(t, uint64(2), logs.Version(), "TakeAll must count as a write plus a reset")
}

func TestObserverConcurrentWritesAndReset(t *testing.T) {
	core, logs := New(zap.InfoLevel)
	ent := zapcore.Entry{Level: zap.InfoLevel, Message: "hello"}

	const writers = 8
	const writesPerWriter = 200

	var wg sync.WaitGroup
	wg.Add(writers)
	for i := 0; i < writers; i++ {
		go func() {
			defer wg.Done()
			for j := 0; j < writesPerWriter; j++ {
				// Writes racing a reset may be rolled back; that is the
				// contract being exercised here.
				_ = core.Write(ent, nil)
			}
		}()
	}

	taken := 0
	for i := 0; i < 50; i++ {
		taken += len(logs.TakeAll())
	}
	wg.Wait()

	// Whatever survived the resets plus whatever was taken must account for
	// every committed write: rolled-back writes neither appear nor advance
	// the version.
	remaining := logs.All()
	committed := taken + len(remaining)
	resets := 50
	assert.Equal(t, uint64(committed+resets), logs.Version(),
		"version must reflect exactly the committed writes and resets")
	for _, e := range remaining {
		assert.Equal(t, "hello", e.Message)
	}

	require.NoError(t, logs.Close())
}

func TestObserverFailureContext(t *testing.T) {
	_, logs := New(zap.InfoLevel)

	_, ok := logs.Failure()
	assert.False(t, ok, "fresh observer must not report a failure")

	require.NoError(t, logs.Close())
	assert.ErrorIs(t, logs.Reset(), logstate.ErrClosed)

	failure, ok := logs.Failure()
	require.True(t, ok, "rejected operation must retain failure context")
	assert.Equal(t, "Reset", failure.Op)
	assert.ErrorIs(t, failure.Err, logstate.ErrClosed)
}
