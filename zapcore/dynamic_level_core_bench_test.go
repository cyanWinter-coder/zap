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
	"testing"

	//revive:disable:dot-imports
	. "go.uber.org/zap/zapcore"
)

func BenchmarkDynamicCore_Enabled(b *testing.B) {
	dc := NewDynamicLevelCore(newRecordingCore(InfoLevel))
	b.Cleanup(func() { _ = dc.Close() })

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = dc.Enabled(InfoLevel)
	}
}

func BenchmarkDynamicCore_CheckWrite(b *testing.B) {
	base := newRecordingCore(InfoLevel)
	dc := NewDynamicLevelCore(base)
	b.Cleanup(func() { _ = dc.Close() })

	ent := Entry{Level: InfoLevel, Message: "bench"}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		ce := dc.Check(ent, nil)
		if ce != nil {
			ce.Write()
		}
	}
}

func BenchmarkDynamicCore_ChangeLevel(b *testing.B) {
	dc := NewDynamicLevelCore(newRecordingCore(InfoLevel))
	b.Cleanup(func() { _ = dc.Close() })

	ctx := context.Background()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		lvl := InfoLevel
		if i&1 == 0 {
			lvl = DebugLevel
		}
		if _, err := dc.ChangeLevel(ctx, "", lvl); err != nil {
			b.Fatal(err)
		}
	}
}
