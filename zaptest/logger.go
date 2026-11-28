// Copyright (c) 2017 Uber Technologies, Inc.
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

package zaptest

import (
	"bytes"

	"go.uber.org/zap"
	"go.uber.org/zap/internal/logstate"
	"go.uber.org/zap/zapcore"
)

// Failure describes a test-log operation that was rejected or rolled back
// because it conflicted with a concurrent reset or close. It is an alias of
// logstate.Failure.
type Failure = logstate.Failure

// LoggerOption configures the test logger built by NewLogger.
type LoggerOption interface {
	applyLoggerOption(*loggerOptions)
}

type loggerOptions struct {
	Level      zapcore.LevelEnabler
	zapOptions []zap.Option
}

type loggerOptionFunc func(*loggerOptions)

func (f loggerOptionFunc) applyLoggerOption(opts *loggerOptions) {
	f(opts)
}

// Level controls which messages are logged by a test Logger built by
// NewLogger.
func Level(enab zapcore.LevelEnabler) LoggerOption {
	return loggerOptionFunc(func(opts *loggerOptions) {
		opts.Level = enab
	})
}

// WrapOptions adds zap.Option's to a test Logger built by NewLogger.
func WrapOptions(zapOpts ...zap.Option) LoggerOption {
	return loggerOptionFunc(func(opts *loggerOptions) {
		opts.zapOptions = zapOpts
	})
}

// NewLogger builds a new Logger that logs all messages to the given
// testing.TB.
//
//	logger := zaptest.NewLogger(t)
//
// Use this with a *testing.T or *testing.B to get logs which get printed only
// if a test fails or if you ran go test -v.
//
// The returned logger defaults to logging debug level messages and above.
// This may be changed by passing a zaptest.Level during construction.
//
//	logger := zaptest.NewLogger(t, zaptest.Level(zap.WarnLevel))
//
// You may also pass zap.Option's to customize test logger.
//
//	logger := zaptest.NewLogger(t, zaptest.WrapOptions(zap.AddCaller()))
//
// The logger's core and its error output write through copies of a single
// TestingWriter, so all of the logger's output advances one shared state
// version (see TestingWriter.Version).
func NewLogger(t TestingT, opts ...LoggerOption) *zap.Logger {
	cfg := loggerOptions{
		Level: zapcore.DebugLevel,
	}
	for _, o := range opts {
		o.applyLoggerOption(&cfg)
	}

	writer := NewTestingWriter(t)
	zapOptions := []zap.Option{
		// Send zap errors to the same writer and mark the test as failed if
		// that happens.
		zap.ErrorOutput(writer.WithMarkFailed(true)),
	}
	zapOptions = append(zapOptions, cfg.zapOptions...)

	return zap.New(
		zapcore.NewCore(
			zapcore.NewConsoleEncoder(zap.NewDevelopmentEncoderConfig()),
			writer,
			cfg.Level,
		),
		zapOptions...,
	)
}

// TestingWriter is a WriteSyncer that writes to the given testing.TB.
//
// All copies of a TestingWriter (for example, those made by WithMarkFailed)
// share a single versioned state: each committed Write advances one common
// version, and Close applies to every copy at once. A write is staged and
// then committed atomically, so its output never becomes visible before
// commit.
type TestingWriter struct {
	t TestingT

	// If true, the test will be marked as failed if this TestingWriter is
	// ever used.
	markFailed bool

	// state coordinates the write/close lifecycle across all copies of this
	// writer. It is nil only for the zero value of TestingWriter, which has
	// no lifecycle to coordinate.
	state *logstate.State
}

// NewTestingWriter builds a new TestingWriter that writes to the given
// testing.TB.
//
// Use this if you need more flexibility when creating *zap.Logger
// than zaptest.NewLogger() provides.
//
// E.g., if you want to use custom core with zaptest.TestingWriter:
//
//	encoder := newCustomEncoder()
//	writer := zaptest.NewTestingWriter(t)
//	level := zap.NewAtomicLevelAt(zapcore.DebugLevel)
//
//	core := newCustomCore(encoder, writer, level)
//
//	logger := zap.New(core, zap.AddCaller())
func NewTestingWriter(t TestingT) TestingWriter {
	return TestingWriter{t: t, state: &logstate.State{}}
}

// WithMarkFailed returns a copy of this TestingWriter with markFailed set to
// the provided value. The copy shares this writer's versioned state.
func (w TestingWriter) WithMarkFailed(v bool) TestingWriter {
	w.markFailed = v
	return w
}

// Write writes bytes from p to the underlying testing.TB.
//
// The write is committed atomically against the writer's shared state. After
// Close, Write is rejected: the bytes are dropped rather than delivered to
// the testing.TB, and an error is returned.
func (w TestingWriter) Write(p []byte) (n int, err error) {
	n = len(p)

	// Strip trailing newline because t.Log always adds one.
	p = bytes.TrimRight(p, "\n")

	st := w.state
	if st == nil {
		// Zero-value TestingWriter: no shared lifecycle to coordinate.
		st = &logstate.State{}
	}
	tok, ok := st.Begin("Write")
	if !ok {
		return 0, logstate.ErrClosed
	}
	if err := st.Commit(tok, func() {
		// Note: t.Log is safe for concurrent use.
		w.t.Logf("%s", p)
		if w.markFailed {
			w.t.Fail()
		}
	}); err != nil {
		return 0, err
	}

	return n, nil
}

// Close shuts the writer down: it blocks new writes and waits for in-flight
// writes to finish. Writes attempted after Close — through any copy of this
// writer — are rejected and cannot resurrect it.
//
// Close is idempotent: repeated and concurrent calls all observe the single
// result of the first.
func (w TestingWriter) Close() error {
	if w.state == nil {
		return nil
	}
	return w.state.Close()
}

// Version returns the current state version shared by all copies of this
// writer. The version advances by one for every committed write.
func (w TestingWriter) Version() uint64 {
	if w.state == nil {
		return 0
	}
	return w.state.Version()
}

// Failure returns the failure context of the most recent write that was
// rejected or rolled back. The second return value reports whether any
// failure has been recorded.
func (w TestingWriter) Failure() (Failure, bool) {
	if w.state == nil {
		return Failure{}, false
	}
	return w.state.Failure()
}

// Sync commits the current contents (a no-op for TestingWriter).
func (w TestingWriter) Sync() error {
	return nil
}
