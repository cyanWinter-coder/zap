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

package zaptest

import (
	"fmt"
	"io"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"go.uber.org/zap/internal/logstate"
)

func TestTestingWriterVersionSharedAcrossCopies(t *testing.T) {
	ts := newTestLogSpy(t)
	w := NewTestingWriter(ts)
	marked := w.WithMarkFailed(true)

	assert.Zero(t, w.Version(), "fresh writer must start at version zero")
	assert.Zero(t, marked.Version(), "copies must share the same version")

	_, err := io.WriteString(w, "one\n")
	require.NoError(t, err)
	assert.Equal(t, uint64(1), w.Version())
	assert.Equal(t, uint64(1), marked.Version(), "writes through one copy must advance the shared version")

	_, err = io.WriteString(marked, "two\n")
	require.NoError(t, err)
	assert.Equal(t, uint64(2), w.Version())
}

func TestTestingWriterClose(t *testing.T) {
	ts := newTestLogSpy(t)
	w := NewTestingWriter(ts)

	_, err := io.WriteString(w, "before close\n")
	require.NoError(t, err)
	require.NoError(t, w.Close())

	// Close blocks new operations: late data is dropped, not delivered, and
	// cannot resurrect the writer.
	n, err := w.Write([]byte("after close\n"))
	assert.ErrorIs(t, err, logstate.ErrClosed)
	assert.Zero(t, n, "rejected write must report zero bytes written")
	assert.Equal(t, uint64(1), w.Version(), "rejected write must not advance the version")

	// Close is idempotent: repeated calls observe the single result.
	require.NoError(t, w.Close())
	require.NoError(t, w.WithMarkFailed(true).Close(), "Close through a copy must observe the same result")

	failure, ok := w.Failure()
	assert.False(t, ok, "rejected writes must not be recorded as rollbacks, got %+v", failure)
}

func TestTestingWriterConcurrentWritesAndClose(t *testing.T) {
	ts := newLockedLogSpy(t)
	w := NewTestingWriter(ts)

	const writers = 8
	const writesPerWriter = 100

	var wg sync.WaitGroup
	wg.Add(writers)
	for i := 0; i < writers; i++ {
		go func(i int) {
			defer wg.Done()
			for j := 0; j < writesPerWriter; j++ {
				// Writes racing Close may be rejected; that is the contract
				// being exercised here.
				_, _ = fmt.Fprintf(w, "writer %d message %d\n", i, j)
			}
		}(i)
	}

	require.NoError(t, w.Close())
	wg.Wait()

	// Every committed write advanced the shared version exactly once, and
	// each delivered exactly one line to the testing.TB.
	assert.Equal(t, uint64(ts.count()), w.Version(),
		"version must equal the number of committed writes")
}

// lockedLogSpy is a thread-safe TestingT that counts logged messages.
type lockedLogSpy struct {
	TestingT

	mu       sync.Mutex
	messages []string
}

func newLockedLogSpy(t *testing.T) *lockedLogSpy {
	return &lockedLogSpy{TestingT: t}
}

func (s *lockedLogSpy) Logf(format string, args ...interface{}) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.messages = append(s.messages, fmt.Sprintf(format, args...))
}

func (s *lockedLogSpy) count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.messages)
}
