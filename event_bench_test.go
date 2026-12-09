/*
 * SPDX-FileCopyrightText: © 2017-2025 Istari Digital, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */

package ristretto

import "testing"

func newBenchCache(tracerSize int) *Cache[uint64, uint64] {
	c, err := NewCache(&Config[uint64, uint64]{
		NumCounters:        1e7,
		MaxCost:            1 << 20,
		BufferItems:        64,
		IgnoreInternalCost: true,
		EventBufferSize:    tracerSize,
	})
	if err != nil {
		panic(err)
	}
	return c
}

// BenchmarkSetDisabled/BenchmarkSetTraced bracket the per-Set cost of the
// optional event trajectory. The disabled variant is the baseline: its tracer
// is nil, so each call site only evaluates a nil-pointer branch.
func BenchmarkSetDisabled(b *testing.B) {
	c := newBenchCache(0)
	defer c.Close()
	b.ReportAllocs()
	b.ResetTimer()
	for i := uint64(0); i < uint64(b.N); i++ {
		c.Set(i%100000, i, 1)
	}
}

func BenchmarkSetTraced(b *testing.B) {
	c := newBenchCache(defaultEventCapacity)
	defer c.Close()
	b.ReportAllocs()
	b.ResetTimer()
	for i := uint64(0); i < uint64(b.N); i++ {
		c.Set(i%100000, i, 1)
	}
}

func BenchmarkGetDisabled(b *testing.B) {
	c := newBenchCache(0)
	defer c.Close()
	for i := uint64(0); i < 100000; i++ {
		c.Set(i, i, 1)
	}
	c.Wait()
	b.ReportAllocs()
	b.ResetTimer()
	for i := uint64(0); i < uint64(b.N); i++ {
		c.Get(i % 100000)
	}
}

func BenchmarkGetTraced(b *testing.B) {
	c := newBenchCache(defaultEventCapacity)
	defer c.Close()
	for i := uint64(0); i < 100000; i++ {
		c.Set(i, i, 1)
	}
	c.Wait()
	c.DrainEvents()
	b.ReportAllocs()
	b.ResetTimer()
	for i := uint64(0); i < uint64(b.N); i++ {
		c.Get(i % 100000)
	}
}

// BenchmarkTracerRecord isolates the ring write itself under contention.
func BenchmarkTracerRecord(b *testing.B) {
	tr := newEventTracer(defaultEventCapacity)
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			tr.record(EventSet, 1, 1)
		}
	})
}

// BenchmarkTracerDrain measures the cost of a consumer emptying a full ring.
func BenchmarkTracerDrain(b *testing.B) {
	tr := newEventTracer(defaultEventCapacity)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		b.StopTimer()
		for j := 0; j < defaultEventCapacity; j++ {
			tr.record(EventSet, uint64(j), 1)
		}
		b.StartTimer()
		events := tr.drain()
		if len(events) != defaultEventCapacity {
			b.Fatalf("drain returned %d events, want %d", len(events), defaultEventCapacity)
		}
	}
}

// BenchmarkTraceDisabled isolates the cost of the trace call when tracing is
// off: it must be a single predictable nil branch with no measurable work.
func BenchmarkTraceDisabled(b *testing.B) {
	var tr *eventTracer // nil, exactly like a cache with EventBufferSize == 0
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			tr.record(EventGetHit, 1, 0)
		}
	})
}

// BenchmarkTraceEnabled is the same call with a live ring, for contrast.
func BenchmarkTraceEnabled(b *testing.B) {
	tr := newEventTracer(defaultEventCapacity)
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			tr.record(EventGetHit, 1, 0)
		}
	})
}
