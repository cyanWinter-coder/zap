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

package zap_test

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
)

// The transactional dynamic core must slot into the ordinary zap construction
// path without changing any existing call contract: a normal Logger built on
// top of it keeps honoring Check/Write and reacts to transactional level
// changes at runtime.
func TestDynamicCore_EndToEndWithLogger(t *testing.T) {
	observed, logs := observer.New(zapcore.InfoLevel)
	dc := zapcore.NewDynamicLevelCore(observed)
	t.Cleanup(func() {
		assert.NoError(t, dc.Close())
		assert.NoError(t, dc.Close(), "Close is repeatable")
	})

	logger := zap.New(dc)
	defer func() { _ = logger.Sync() }()

	logger.Debug("debug-before")
	logger.Info("info-before")

	// Transactional raise to WarnLevel.
	res, err := dc.ChangeLevel(context.Background(), "raise-to-warn", zapcore.WarnLevel)
	require.NoError(t, err)
	assert.Equal(t, zapcore.WarnLevel, res.Level)

	logger.Info("info-after-raise") // filtered
	logger.Warn("warn-after-raise") // admitted

	msgs := func() []string {
		out := make([]string, 0, logs.Len())
		for _, e := range logs.AllUntimed() {
			out = append(out, e.Message)
		}
		return out
	}()
	assert.ElementsMatch(t,
		[]string{"info-before", "warn-after-raise"},
		msgs,
	)

	// A rolled-back change leaves the logger on the previous complete commit.
	txn, err := dc.BeginLevelChange("rollback-op", zapcore.ErrorLevel)
	require.NoError(t, err)
	require.Equal(t, zapcore.WarnLevel, dc.Level())
	txn.Rollback()
	assert.Equal(t, zapcore.WarnLevel, dc.Level())
	logger.Warn("warn-still-admitted")
	assert.Equal(t, 3, logs.Len())
}

// With-derived loggers share the transactional state of the parent core.
func TestDynamicCore_WithSharesState(t *testing.T) {
	observed, logs := observer.New(zapcore.InfoLevel)
	dc := zapcore.NewDynamicLevelCore(observed)
	t.Cleanup(func() { _ = dc.Close() })

	base := zap.New(dc)
	child := base.With(zap.String("component", "worker"))

	_, err := dc.ChangeLevel(context.Background(), "to-error", zapcore.ErrorLevel)
	require.NoError(t, err)

	child.Info("info-suppressed")
	child.Error("error-emitted")

	require.Equal(t, 1, logs.Len())
	assert.Equal(t, "error-emitted", logs.AllUntimed()[0].Message)
	assert.Equal(t, "worker", logs.AllUntimed()[0].ContextMap()["component"])
}
