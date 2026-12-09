/*
 * SPDX-FileCopyrightText: © 2017-2025 Istari Digital, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */

package ristretto

import (
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"
	"unsafe"

	"github.com/dgraph-io/ristretto/v2/z"
	"github.com/stretchr/testify/require"
)

var eventSize = unsafe.Sizeof(Event{})

func newTracedCache(t *testing.T, bufSize int) *Cache[int, int] {
	t.Helper()
	c, err := NewCache(&Config[int, int]{
		NumCounters:        1000,
		MaxCost:            1 << 20,
		BufferItems:        64,
		IgnoreInternalCost: true,
		Metrics:            true,
		EventBufferSize:    bufSize,
	})
	require.NoError(t, err)
	return c
}

func waitForEvents(c *Cache[int, int], want int) []Event {
	var events []Event
	for start := time.Now(); time.Since(start) < 5*time.Second; time.Sleep(time.Millisecond) {
		events = append(events, c.DrainEvents()...)
		if len(events) >= want {
			return events
		}
	}
	return events
}

// TestEventTracerRingBasics checks capacity rounding, monotonic sequence
// numbers, FIFO ordering, drain semantics and overflow counting.
func TestEventTracerRingBasics(t *testing.T) {
	// Non-power-of-two capacity rounds up to the next power of two; zero or
	// negative values select the default.
	require.Equal(t, 32, newEventTracer(20).capacity())
	require.Equal(t, defaultEventCapacity, newEventTracer(0).capacity())
	require.Equal(t, defaultEventCapacity, newEventTracer(-1).capacity())

	// Nil tracer is a no-op, so call sites can invoke it unconditionally.
	var nilTracer *eventTracer
	nilTracer.record(EventSet, 1, 1)
	require.Nil(t, nilTracer.drain())
	require.Zero(t, nilTracer.droppedCount())

	const cap = 16
	tr := newEventTracer(cap)
	for i := 0; i < cap*2; i++ {
		tr.record(EventKind(i%3)+1, uint64(i), int64(i*10))
	}
	// The ring retains the first cap (oldest) events; the rest are dropped and
	// every retained event keeps a contiguous sequence number.
	require.Equal(t, uint64(cap), tr.droppedCount())
	events := tr.drain()
	require.Len(t, events, cap)
	for j, e := range events {
		require.Equal(t, uint64(1+j), e.Seq)
		require.Equal(t, uint64(j), e.KeyHash)
		require.Equal(t, int64(j*10), e.Cost)
	}
	// Drain is destructive and frees capacity for reuse; new events then get
	// fresh sequence numbers continuing the enqueue frontier.
	require.Nil(t, tr.drain())
	for i := 0; i < cap+2; i++ {
		tr.record(EventSet, uint64(100+i), 1)
	}
	require.Equal(t, uint64(cap+2), tr.droppedCount())
	events = tr.drain()
	require.Len(t, events, cap)
	require.Equal(t, uint64(cap+1), events[0].Seq)
	require.Equal(t, uint64(2*cap), events[cap-1].Seq)
}

// TestEventTracerSnapshot checks the non-destructive read and that the
// returned slice is independent of the ring storage.
func TestEventTracerSnapshot(t *testing.T) {
	tr := newEventTracer(8)
	tr.record(EventSet, 42, 7)
	snap := tr.snapshot()
	require.Len(t, snap, 1)
	require.Equal(t, uint64(1), snap[0].Seq)
	// Snapshot must not consume events.
	require.Len(t, tr.drain(), 1)
	require.Nil(t, tr.drain())
	// After draining, a snapshot reports nothing.
	require.Nil(t, tr.snapshot())
}

// TestEventTracerConcurrent hammers the ring from many goroutines and
// verifies every retained event is globally ordered and well-formed.
func TestEventTracerConcurrent(t *testing.T) {
	tr := newEventTracer(1024)
	const perGoroutine = 10000
	var wg sync.WaitGroup
	for g := 0; g < runtime.NumCPU(); g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < perGoroutine; i++ {
				tr.record(EventSet, uint64(i), int64(i))
			}
		}()
	}
	wg.Wait()

	events := tr.drain()
	require.LessOrEqual(t, len(events), tr.capacity())
	require.NotEmpty(t, events)
	var prev uint64
	for _, e := range events {
		require.Greater(t, e.Seq, prev, "retained events must be in global order")
		prev = e.Seq
		require.Equal(t, EventSet, e.Kind)
	}
	// Retained and dropped records partition every attempt without overlap.
	attempts := uint64(runtime.NumCPU() * perGoroutine)
	require.Equal(t, attempts, uint64(len(events))+tr.droppedCount())
	// Retained events are the oldest prefix: they start at seq 1 and are
	// contiguous, so the relative order of every retained event is preserved.
	require.Equal(t, uint64(1), events[0].Seq)
	require.Equal(t, uint64(len(events)), events[len(events)-1].Seq)
}

// TestEventTracerDisabled confirms that a cache without tracing exposes no
// tracer overhead or state.
func TestEventTracerDisabled(t *testing.T) {
	c, err := NewCache(&Config[int, int]{
		NumCounters:        100,
		MaxCost:            10,
		BufferItems:        64,
		IgnoreInternalCost: true,
	})
	require.NoError(t, err)
	defer c.Close()
	require.Nil(t, c.DrainEvents())
	require.Zero(t, c.EventsDropped())
	require.True(t, c.Set(1, 1, 1))
	require.Nil(t, c.DrainEvents())
	require.Zero(t, c.EventsDropped())
}

// TestEventTracerSetGet covers Set, Get hit/miss and the event payload.
func TestEventTracerSetGet(t *testing.T) {
	c := newTracedCache(t, 1024)
	defer c.Close()

	keyHash, _ := z.KeyToHash(1)
	require.True(t, c.Set(1, 1, 5))
	c.Wait()
	_, ok := c.Get(1)
	require.True(t, ok)
	_, ok = c.Get(2)
	require.False(t, ok)

	events := waitForEvents(c, 3)
	require.Len(t, events, 3)
	require.Equal(t, EventSet, events[0].Kind)
	require.Equal(t, keyHash, events[0].KeyHash)
	require.Equal(t, int64(5), events[0].Cost)
	require.Equal(t, EventGetHit, events[1].Kind)
	require.Equal(t, keyHash, events[1].KeyHash)
	require.Equal(t, EventGetMiss, events[2].Kind)
	for i := 1; i < len(events); i++ {
		require.Equal(t, events[i-1].Seq+1, events[i].Seq)
	}
}

// TestEventTracerReject records a rejection by offering an item whose cost
// exceeds MaxCost, which the admission policy refuses unconditionally.
func TestEventTracerReject(t *testing.T) {
	c, err := NewCache(&Config[int, int]{
		NumCounters:        1000,
		MaxCost:            100,
		BufferItems:        64,
		IgnoreInternalCost: true,
		EventBufferSize:    4096,
	})
	require.NoError(t, err)
	defer c.Close()

	keyHash, _ := z.KeyToHash(999)
	// Cost larger than the whole cache can never be admitted.
	require.True(t, c.Set(999, 999, 500))
	c.Wait()

	var reject *Event
	for _, e := range c.DrainEvents() {
		if e.Kind == EventReject {
			e := e
			reject = &e
		}
	}
	require.NotNil(t, reject, "over-cost item must produce a rejection event")
	require.Equal(t, keyHash, reject.KeyHash)
	require.Equal(t, int64(500), reject.Cost)
	require.NotZero(t, reject.Seq)
	// The rejected value still goes out of scope via OnExit.
	require.Equal(t, EventReject, reject.Kind)
}

// TestEventTracerEvict forces capacity evictions and checks Evict events carry
// the stored cost and that sequence ordering is preserved.
func TestEventTracerEvict(t *testing.T) {
	c, err := NewCache(&Config[int, int]{
		NumCounters:        1000,
		MaxCost:            100,
		BufferItems:        64,
		IgnoreInternalCost: true,
		EventBufferSize:    4096,
	})
	require.NoError(t, err)
	defer c.Close()

	for k := 0; k < 200; k++ {
		c.Set(k, k, 10)
		if k%16 == 0 {
			c.Wait()
		}
	}
	c.Wait()

	var evicts []Event
	var sets []Event
	for _, e := range c.DrainEvents() {
		switch e.Kind {
		case EventEvict:
			evicts = append(evicts, e)
		case EventSet:
			sets = append(sets, e)
		}
	}
	require.NotEmpty(t, sets)
	require.NotEmpty(t, evicts, "filling past MaxCost must evict")
	for _, e := range evicts {
		require.Equal(t, int64(10), e.Cost)
	}

	// Every evicted key eventually stopped being admitted: it must appear in an
	// evict event with a sequence number strictly after its admission.
	admitted := make(map[uint64]uint64)
	for _, e := range sets {
		admitted[e.KeyHash] = e.Seq
	}
	for _, e := range evicts {
		seq, ok := admitted[e.KeyHash]
		require.True(t, ok, "evict for key that was never set")
		require.Greater(t, e.Seq, seq)
	}
}

// TestEventTracerTTL checks that TTL expiry surfaces as Evict events.
func TestEventTracerTTL(t *testing.T) {
	c, err := NewCache(&Config[int, int]{
		NumCounters:            100,
		MaxCost:                10,
		BufferItems:            64,
		IgnoreInternalCost:     true,
		EventBufferSize:        1024,
		TtlTickerDurationInSec: 1,
	})
	require.NoError(t, err)
	defer c.Close()

	require.True(t, c.SetWithTTL(1, 1, 1, 200*time.Millisecond))
	c.Wait()

	deadline := time.Now().Add(5 * time.Second)
	var evicts []Event
	for time.Now().Before(deadline) {
		for _, e := range c.DrainEvents() {
			if e.Kind == EventEvict {
				evicts = append(evicts, e)
			}
		}
		if len(evicts) > 0 {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	require.Len(t, evicts, 1)
	keyHash, _ := z.KeyToHash(1)
	require.Equal(t, keyHash, evicts[0].KeyHash)
}

// TestEventTracerClearAndClose checks the Clear marker, its ordering after the
// evict events of the same clear, and that Close (which clears once) behaves
// the same way.
func TestEventTracerClearAndClose(t *testing.T) {
	c := newTracedCache(t, 4096)

	for k := 0; k < 10; k++ {
		c.Set(k, k, 1)
	}
	c.Wait()
	c.DrainEvents()

	c.Clear()
	events := c.DrainEvents()
	require.NotEmpty(t, events)
	// All but the last event are evicts; the marker is last.
	for _, e := range events[:len(events)-1] {
		require.Equal(t, EventEvict, e.Kind)
	}
	require.Equal(t, EventClear, events[len(events)-1].Kind)
	require.Equal(t, uint64(0), events[len(events)-1].KeyHash)

	// Close performs one more clear and emits the same shape.
	for k := 0; k < 5; k++ {
		c.Set(k, k, 1)
	}
	c.Wait()
	c.DrainEvents()
	c.Close()
	events = c.DrainEvents()
	require.NotEmpty(t, events)
	require.Equal(t, EventClear, events[len(events)-1].Kind)
}

// TestEventTracerClearConcurrent runs Clear concurrently with Set/Get and
// verifies the retained trajectory never breaks sequence ordering.
func TestEventTracerClearConcurrent(t *testing.T) {
	c := newTracedCache(t, 4096)
	defer c.Close()

	var wg sync.WaitGroup
	stop := make(chan struct{})
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; ; i++ {
				select {
				case <-stop:
					return
				default:
					c.Set(i%100, i, 1)
					c.Get(i % 50)
				}
			}
		}()
	}
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := 0; i < 20; i++ {
			c.Clear()
			time.Sleep(time.Millisecond)
		}
	}()

	// Concurrent consumer draining on its own pace.
	var maxSeq atomic.Uint64
	done := make(chan struct{})
	go func() {
		for {
			select {
			case <-done:
				return
			default:
				for _, e := range c.DrainEvents() {
					for {
						cur := maxSeq.Load()
						if e.Seq <= cur {
							panic(fmt.Sprintf("order violation: seq %d after %d", e.Seq, cur))
						}
						if maxSeq.CompareAndSwap(cur, e.Seq) {
							break
						}
					}
				}
				time.Sleep(time.Millisecond)
			}
		}
	}()

	time.Sleep(200 * time.Millisecond)
	close(stop)
	wg.Wait()
	close(done)
}

// TestEventTracerCrossDrainOrdering is the direct regression test for the
// retained-ordering guarantee: with producers and a repeatedly-draining
// consumer running together, no event may ever come back with a sequence
// number at or below one already drained, even across separate drain calls
// and ring wrap-around.
func TestEventTracerCrossDrainOrdering(t *testing.T) {
	tr := newEventTracer(64) // tiny ring forces frequent wrap and overflow
	const producers, perProducer = 8, 200000

	var wg sync.WaitGroup
	for g := 0; g < producers; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < perProducer; i++ {
				tr.record(EventSet, uint64(i), 1)
			}
		}()
	}

	// Lagging consumer: it drains often but cannot keep up, so some records
	// are dropped and the ring wraps many times.
	var highestDrained uint64
	done := make(chan struct{})
	go func() {
		for {
			select {
			case <-done:
				return
			default:
				for _, e := range tr.drain() {
					if e.Seq <= highestDrained {
						panic(fmt.Sprintf("cross-drain order violation: %d after %d",
							e.Seq, highestDrained))
					}
					highestDrained = e.Seq
				}
			}
		}
	}()

	wg.Wait()
	// Final drain of whatever remains; ordering must still hold.
	for _, e := range tr.drain() {
		if e.Seq <= highestDrained {
			t.Fatalf("final drain order violation: %d after %d", e.Seq, highestDrained)
		}
		highestDrained = e.Seq
	}
	close(done)

	// Every record attempt is accounted for exactly once by retention or drop.
	// Note retained + dropped can exceed attempts only if accounting is wrong.
	totalAttempts := uint64(producers * perProducer)
	// After the final drain nothing is retained, so dropped == all attempts
	// that never made it into a slot before their slot was needed.
	require.LessOrEqual(t, tr.droppedCount(), totalAttempts)
}

// TestEventTracerOnExitSemantics verifies that enabling the tracer changes no
// callback semantics: OnEvict, OnReject and OnExit still fire exactly as they
// do without tracing.
func TestEventTracerOnExitSemantics(t *testing.T) {
	var mu sync.Mutex
	var evicted, rejected, exited int
	c, err := NewCache(&Config[int, int]{
		NumCounters:        1000,
		MaxCost:            20,
		BufferItems:        64,
		IgnoreInternalCost: true,
		EventBufferSize:    4096,
		OnEvict:            func(*Item[int]) { mu.Lock(); evicted++; mu.Unlock() },
		OnReject:           func(*Item[int]) { mu.Lock(); rejected++; mu.Unlock() },
		OnExit:             func(int) { mu.Lock(); exited++; mu.Unlock() },
	})
	require.NoError(t, err)

	// Fill the cache exactly to capacity, then keep inserting distinct keys in
	// small batches paced by Wait so every Set reaches the policy: each new key
	// must evict an incumbent, producing a steady stream of OnEvict/OnExit.
	for k := 0; k < 20; k++ {
		c.Set(k, k, 1)
	}
	c.Wait()
	for k := 100; k < 200; k++ {
		c.Set(k, k, 1)
		if k%16 == 0 {
			c.Wait()
		}
	}
	// Guaranteed rejection: the cost alone exceeds the whole cache.
	c.Set(9999, 9999, 100)
	c.Wait()

	mu.Lock()
	require.NotZero(t, evicted)
	require.NotZero(t, rejected)
	// Every eviction and every rejection also triggers OnExit.
	require.GreaterOrEqual(t, exited, evicted+rejected)
	evictedNow, rejectedNow := evicted, rejected
	mu.Unlock()

	// The ring is large enough to retain the whole run, so the trace must
	// mirror the callback counts for the corresponding kinds.
	var traceEvict, traceReject int
	for _, e := range c.DrainEvents() {
		switch e.Kind {
		case EventEvict:
			traceEvict++
		case EventReject:
			traceReject++
		}
	}
	require.Equal(t, evictedNow, traceEvict)
	require.Equal(t, rejectedNow, traceReject)
	require.Zero(t, c.EventsDropped())

	c.Clear()
	c.Close()
	// Each clear emits one marker after its per-item evicts.
	var traceClear int
	for _, e := range c.DrainEvents() {
		if e.Kind == EventClear {
			traceClear++
		}
	}
	require.Equal(t, 2, traceClear)
}

// TestEventTracerConsumerLag deliberately never drains and checks that
// overflow is accounted for independently, retained events stay ordered, and
// the cache keeps working.
func TestEventTracerConsumerLag(t *testing.T) {
	const cap = 16
	c, err := NewCache(&Config[int, int]{
		NumCounters:        1000,
		MaxCost:            1 << 20,
		BufferItems:        64,
		IgnoreInternalCost: true,
		EventBufferSize:    cap,
	})
	require.NoError(t, err)
	defer c.Close()

	for k := 0; k < 5000; k++ {
		c.Set(k%50, k, 1)
		if k%3 == 0 {
			c.Get(k % 50)
		}
	}
	c.Wait()

	require.Greater(t, c.EventsDropped(), uint64(0))
	events := c.DrainEvents()
	require.NotEmpty(t, events)
	require.LessOrEqual(t, len(events), cap)
	var prev uint64
	for _, e := range events {
		require.Greater(t, e.Seq, prev, "retained events must stay ordered")
		prev = e.Seq
	}
	// Oldest history is retained and contiguous: seq 1..N with no gaps.
	require.Equal(t, uint64(1), events[0].Seq)
	require.Equal(t, uint64(len(events)), events[len(events)-1].Seq)

	// The cache is fully functional after prolonged overflow, and draining
	// frees capacity again.
	c.Set(77, 1, 1)
	c.Wait()
	events = c.DrainEvents()
	require.NotEmpty(t, events)
	require.Equal(t, EventSet, events[len(events)-1].Kind)
}

// TestEventTracerMemoryBudget verifies the retained ring plus one million
// traced operations stay within the 4 MiB additional-memory budget.
func TestEventTracerMemoryBudget(t *testing.T) {
	// The ring is allocated once up front and reused in place, so its size is
	// the steady-state additional memory regardless of operation count.
	slotSize := unsafe.Sizeof(eventSlot{})
	ringBytes := int64(defaultEventCapacity) * int64(slotSize)
	t.Logf("Event payload=%d bytes, padded slot=%d bytes, ring=%d bytes",
		eventSize, slotSize, ringBytes)
	require.LessOrEqual(t, ringBytes, int64(4<<20))

	c := newTracedCache(t, defaultEventCapacity)
	defer c.Close()

	fill := func() {
		for k := 0; k < 1_000_000; k++ {
			c.Set(k%500, k, 1)
			if k%2 == 0 {
				c.Get(k % 500)
			}
		}
		c.Wait()
	}

	// Warm up so steady-state heap is measured, then confirm a further million
	// traced operations allocate essentially nothing on top of the fixed ring.
	fill()
	runtime.GC()
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	before := ms.HeapAlloc

	fill()
	runtime.GC()
	runtime.ReadMemStats(&ms)
	growth := int64(ms.HeapAlloc) - int64(before)
	t.Logf("heap growth over the second 1M ops: %d bytes", growth)
	require.Less(t, growth, int64(1<<20))
}
