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
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	. "go.uber.org/zap/zapcore"
)

// lockedBuffer is a concurrency-safe WriteSyncer for tests.
type lockedBuffer struct {
	mu  sync.Mutex
	buf []byte
}

func (b *lockedBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.buf = append(b.buf, p...)
	return len(p), nil
}

func (b *lockedBuffer) Sync() error { return nil }

func (b *lockedBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return string(b.buf)
}

// testEncoderSet builds an EncoderSet whose JSON and console encoders tag
// their output with the generation, so tests can tell which generation
// produced a line.
func testEncoderSet(gen uint64, released *int32) EncoderSet {
	tag := fmt.Sprintf("gen%d", gen)
	jsonCfg := testEncoderConfig()
	jsonCfg.MessageKey = tag + "-msg"
	consoleCfg := testEncoderConfig()
	consoleCfg.MessageKey = tag + "-msg"
	return EncoderSet{
		JSON:    NewJSONEncoder(jsonCfg),
		Console: NewConsoleEncoder(consoleCfg),
		Release: func() {
			if released != nil {
				atomic.AddInt32(released, 1)
			}
		},
	}
}

func mustPipeline(t *testing.T, gen uint64, set EncoderSet, sink *lockedBuffer, opts ...PipelineOption) *GenerationPipeline {
	t.Helper()
	p, err := NewGenerationPipeline(gen, set, sink, opts...)
	require.NoError(t, err)
	t.Cleanup(func() { _ = p.Close() })
	return p
}

func stampAt(t *testing.T, p *GenerationPipeline, fields ...Field) []StampedField {
	t.Helper()
	stamped, err := p.Stamp(fields)
	require.NoError(t, err)
	return stamped
}

func TestGenerationPipelineRejectsInvalidConfig(t *testing.T) {
	sink := &lockedBuffer{}
	_, err := NewGenerationPipeline(0, EncoderSet{}, sink)
	assert.Error(t, err, "missing encoders must be rejected")
	_, err = NewGenerationPipeline(0, testEncoderSet(0, nil), nil)
	assert.Error(t, err, "missing sink must be rejected")
}

// Requirement 1: the state machine publishes every transition under
// well-defined conditions, in order.
func TestGenerationPipelineSwitchTransitions(t *testing.T) {
	sink := &lockedBuffer{}
	var mu sync.Mutex
	var transitions []string
	var commits []uint64
	p := mustPipeline(t, 1, testEncoderSet(1, nil), sink,
		WithTransitionListener(func(from, to PipelineState, gen uint64) {
			mu.Lock()
			defer mu.Unlock()
			transitions = append(transitions, fmt.Sprintf("%s->%s@%d", from, to, gen))
		}),
		WithCommitListener(func(gen uint64) {
			mu.Lock()
			defer mu.Unlock()
			commits = append(commits, gen)
		}),
	)

	err := p.Switch(context.Background(), 2, func(_ context.Context, gen uint64) (EncoderSet, error) {
		// While preparing, the committed generation is still the old one.
		assert.Equal(t, uint64(1), p.Generation())
		assert.Equal(t, PipelinePreparing, p.State())
		return testEncoderSet(gen, nil), nil
	})
	require.NoError(t, err)

	assert.Equal(t, PipelineIdle, p.State())
	assert.Equal(t, uint64(2), p.Generation())
	mu.Lock()
	defer mu.Unlock()
	assert.Equal(t, []string{
		"idle->preparing@1",
		"preparing->committing@1",
		"committing->idle@2",
	}, transitions)
	assert.Equal(t, []uint64{2}, commits, "commit listener must fire exactly once")
}

// Requirement 2: JSON encoder, console encoder, and field encoding share
// one generation; output from a stale generation cannot commit.
func TestGenerationPipelineSharedGeneration(t *testing.T) {
	sink := &lockedBuffer{}
	p := mustPipeline(t, 1, testEncoderSet(1, nil), sink)

	// Capture fields at generation 1, before the switch.
	stale := stampAt(t, p, Field{Key: "k", Type: StringType, String: "old"})

	require.NoError(t, p.Switch(context.Background(), 2, func(_ context.Context, gen uint64) (EncoderSet, error) {
		return testEncoderSet(gen, nil), nil
	}))

	// JSON path commits at generation 2.
	fresh := stampAt(t, p, Field{Key: "k", Type: StringType, String: "new"})
	require.NoError(t, p.WriteEntry(_testEntry, fresh, false))
	assert.Contains(t, sink.String(), "gen2-msg")

	// Console path uses the same generation's console encoder.
	require.NoError(t, p.WriteEntry(_testEntry, fresh, true))
	assert.Contains(t, sink.String(), "gen2-msg")

	// A response produced by generation 1 must not commit.
	before := sink.String()
	err := p.WriteEntry(_testEntry, stale, false)
	assert.ErrorIs(t, err, ErrStaleGeneration)
	assert.Equal(t, before, sink.String(), "stale generation output must not reach the sink")
}

// Requirement 3: mixing old and new field types in one entry is the failure
// boundary and rolls the pipeline back to the most recent safe point.
func TestGenerationPipelineMixedFieldsRollback(t *testing.T) {
	sink := &lockedBuffer{}
	var releasedGen2 int32
	var mu sync.Mutex
	var rollbacks []uint64
	p := mustPipeline(t, 1, testEncoderSet(1, nil), sink,
		WithRollbackListener(func(gen uint64, cause error) {
			mu.Lock()
			defer mu.Unlock()
			rollbacks = append(rollbacks, gen)
			assert.ErrorIs(t, cause, ErrMixedFieldGenerations)
		}),
	)

	require.NoError(t, p.Switch(context.Background(), 2, func(_ context.Context, gen uint64) (EncoderSet, error) {
		return testEncoderSet(gen, &releasedGen2), nil
	}))
	require.Equal(t, uint64(2), p.Generation())

	// An entry mixing generation-2 and generation-1 fields.
	mixed := []StampedField{
		{Field: Field{Key: "a", Type: StringType, String: "x"}, Generation: 2},
		{Field: Field{Key: "b", Type: StringType, String: "y"}, Generation: 1},
	}
	err := p.WriteEntry(_testEntry, mixed, false)
	assert.ErrorIs(t, err, ErrMixedFieldGenerations)

	assert.Equal(t, uint64(1), p.Generation(), "must roll back to the most recent safe point")
	assert.Equal(t, PipelineIdle, p.State())
	assert.Equal(t, int32(1), atomic.LoadInt32(&releasedGen2), "discarded generation's resources must be released")
	assert.Empty(t, sink.String(), "a mixed entry must never reach the sink")

	// Requirement 4: re-triggering a rollback must not accumulate
	// notifications.
	err = p.WriteEntry(_testEntry, mixed, false)
	assert.ErrorIs(t, err, ErrMixedFieldGenerations)
	mu.Lock()
	assert.Equal(t, []uint64{2}, rollbacks, "rollback listener must fire exactly once per generation")
	mu.Unlock()
}

// Requirement 3, edge case: with no earlier safe point, rollback stays at
// the initial generation and still notifies exactly once.
func TestGenerationPipelineRollbackWithoutSafePoint(t *testing.T) {
	sink := &lockedBuffer{}
	var rollbacks int32
	p := mustPipeline(t, 7, testEncoderSet(7, nil), sink,
		WithRollbackListener(func(uint64, error) { atomic.AddInt32(&rollbacks, 1) }),
	)

	mixed := []StampedField{
		{Field: Field{Key: "a", Type: StringType, String: "x"}, Generation: 7},
		{Field: Field{Key: "b", Type: StringType, String: "y"}, Generation: 6},
	}
	assert.ErrorIs(t, p.WriteEntry(_testEntry, mixed, false), ErrMixedFieldGenerations)
	assert.Equal(t, uint64(7), p.Generation(), "no earlier safe point: stay at the initial generation")
	assert.Equal(t, int32(1), atomic.LoadInt32(&rollbacks))
}

// Requirement 4: duplicate and concurrent switches are idempotent — the
// build subtask and every notification run exactly once per generation.
func TestGenerationPipelineIdempotentSwitch(t *testing.T) {
	sink := &lockedBuffer{}
	var builds, commits int32
	p := mustPipeline(t, 1, testEncoderSet(1, nil), sink,
		WithCommitListener(func(uint64) { atomic.AddInt32(&commits, 1) }),
	)

	build := func(_ context.Context, gen uint64) (EncoderSet, error) {
		atomic.AddInt32(&builds, 1)
		time.Sleep(10 * time.Millisecond) // widen the race window
		return testEncoderSet(gen, nil), nil
	}

	const workers = 8
	var wg sync.WaitGroup
	errs := make([]error, workers)
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			errs[i] = p.Switch(context.Background(), 2, build)
		}(i)
	}
	wg.Wait()
	for _, err := range errs {
		assert.NoError(t, err)
	}
	assert.Equal(t, int32(1), atomic.LoadInt32(&builds), "concurrent switches to one generation share one build")
	assert.Equal(t, int32(1), atomic.LoadInt32(&commits), "commit notification must not accumulate")

	// Retrying the committed switch is a no-op.
	require.NoError(t, p.Switch(context.Background(), 2, build))
	assert.Equal(t, int32(1), atomic.LoadInt32(&builds))
	assert.Equal(t, int32(1), atomic.LoadInt32(&commits))

	// A switch to a different generation while one is in flight is rejected,
	// not queued.
	started := make(chan struct{})
	finish := make(chan struct{})
	go func() {
		_ = p.Switch(context.Background(), 3, func(context.Context, uint64) (EncoderSet, error) {
			close(started)
			<-finish
			return testEncoderSet(3, nil), nil
		})
	}()
	<-started
	err := p.Switch(context.Background(), 4, build)
	assert.ErrorIs(t, err, ErrSwitchInFlight)
	close(finish)
	require.Eventually(t, func() bool { return p.Generation() == 3 }, time.Second, time.Millisecond)
}

// Requirement 5: cancelling the caller's context aborts the switch
// subtask, restores the safe point, and releases temporary resources.
func TestGenerationPipelineSwitchCancel(t *testing.T) {
	sink := &lockedBuffer{}
	var released int32
	p := mustPipeline(t, 1, testEncoderSet(1, nil), sink)

	ctx, cancel := context.WithCancel(context.Background())
	buildEntered := make(chan struct{})
	errCh := make(chan error, 1)
	go func() {
		errCh <- p.Switch(ctx, 2, func(ctx context.Context, gen uint64) (EncoderSet, error) {
			close(buildEntered)
			<-ctx.Done() // the subtask observes cancellation
			return testEncoderSet(gen, &released), ctx.Err()
		})
	}()
	<-buildEntered
	cancel()
	err := <-errCh
	assert.ErrorIs(t, err, context.Canceled)
	assert.Equal(t, PipelineIdle, p.State())
	assert.Equal(t, uint64(1), p.Generation(), "cancelled switch must leave the safe point in place")
	assert.Equal(t, int32(1), atomic.LoadInt32(&released), "candidate set's temporary resources must be released")
}

// Requirement 5: Close cancels in-flight subtasks, waits for them, and
// releases all remaining temporary resources. It is idempotent.
func TestGenerationPipelineClosePropagates(t *testing.T) {
	sink := &lockedBuffer{}
	var releasedCurrent, releasedSafe, releasedCandidate int32
	p := mustPipeline(t, 1, testEncoderSet(1, &releasedSafe), sink)
	require.NoError(t, p.Switch(context.Background(), 2, func(_ context.Context, gen uint64) (EncoderSet, error) {
		return testEncoderSet(gen, &releasedCurrent), nil
	}))
	assert.Equal(t, int32(0), atomic.LoadInt32(&releasedSafe), "generation 1 is the safe point and must survive the switch")

	buildEntered := make(chan struct{})
	switchErr := make(chan error, 1)
	go func() {
		switchErr <- p.Switch(context.Background(), 3, func(ctx context.Context, gen uint64) (EncoderSet, error) {
			close(buildEntered)
			<-ctx.Done() // Close must propagate here
			return testEncoderSet(gen, &releasedCandidate), ctx.Err()
		})
	}()
	<-buildEntered

	require.NoError(t, p.Close())
	assert.Error(t, <-switchErr)
	assert.Equal(t, int32(1), atomic.LoadInt32(&releasedCandidate), "cancelled candidate must be released")
	assert.Equal(t, int32(1), atomic.LoadInt32(&releasedCurrent), "current set must be released on Close")
	assert.Equal(t, int32(1), atomic.LoadInt32(&releasedSafe), "safe-point set must be released on Close")

	// Idempotent Close; every operation reports the closed pipeline.
	require.NoError(t, p.Close())
	assert.ErrorIs(t, p.Switch(context.Background(), 4, nil), ErrPipelineClosed)
	_, err := p.Stamp(nil)
	assert.ErrorIs(t, err, ErrPipelineClosed)
	assert.ErrorIs(t, p.WriteEntry(_testEntry, nil, false), ErrPipelineClosed)
}

// Requirement 6: the pipeline composes with the existing API surface —
// encoders built from EncoderConfig, AddSync sinks, and zap field
// constructors work unchanged.
func TestGenerationPipelineExistingAPIComposition(t *testing.T) {
	sink := &lockedBuffer{}
	p := mustPipeline(t, 1, EncoderSet{
		JSON:    NewJSONEncoder(testEncoderConfig()),
		Console: NewConsoleEncoder(testEncoderConfig()),
	}, sink)

	stamped := stampAt(t, p,
		Field{Key: "msg-field", Type: StringType, String: "hello"},
		Field{Key: "answer", Type: Int64Type, Integer: 42},
	)
	require.NoError(t, p.WriteEntry(Entry{Level: InfoLevel, Message: "msg"}, stamped, false))
	assert.Contains(t, sink.String(), `"msg-field":"hello"`)
	assert.Contains(t, sink.String(), `"answer":42`)
	require.NoError(t, p.Sync())
}

// Failing builds roll back to the safe point and report the build error.
func TestGenerationPipelineFailedBuild(t *testing.T) {
	sink := &lockedBuffer{}
	p := mustPipeline(t, 1, testEncoderSet(1, nil), sink)

	boom := errors.New("boom")
	err := p.Switch(context.Background(), 2, func(context.Context, uint64) (EncoderSet, error) {
		return EncoderSet{}, boom
	})
	assert.ErrorIs(t, err, boom)
	assert.Equal(t, PipelineIdle, p.State())
	assert.Equal(t, uint64(1), p.Generation())

	// An incomplete set is rejected without reaching the sink.
	_, err = NewGenerationPipeline(0, EncoderSet{JSON: NewJSONEncoder(testEncoderConfig())}, sink)
	assert.Error(t, err)
}
