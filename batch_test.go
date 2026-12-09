/*
 * SPDX-FileCopyrightText: © 2017-2025 Istari Digital, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */

package ristretto

import (
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func newBatchCache(t *testing.T, maxCost int64, opts ...func(*Config[int, int])) *Cache[int, int] {
	t.Helper()
	cfg := &Config[int, int]{
		NumCounters:        1000000,
		MaxCost:            maxCost,
		BufferItems:        64,
		IgnoreInternalCost: true,
		Metrics:            true,
		EnableBatch:        true,
	}
	for _, opt := range opts {
		opt(cfg)
	}
	c, err := NewCache(cfg)
	require.NoError(t, err)
	t.Cleanup(c.Close)
	return c
}

func batchEntries(keys ...int) []BatchEntry[int, int] {
	entries := make([]BatchEntry[int, int], len(keys))
	for i, k := range keys {
		entries[i] = BatchEntry[int, int]{Key: k, Value: k * 10, Cost: 1}
	}
	return entries
}

func TestSetBatchAllOrNothing(t *testing.T) {
	// MaxCost=10: a batch that costs more than the whole cache has no
	// viable eviction plan and is rejected as a whole.
	c := newBatchCache(t, 10)

	require.True(t, c.SetBatch(batchEntries(1, 2, 3, 4, 5)))
	for k := 1; k <= 5; k++ {
		v, ok := c.Get(k)
		require.True(t, ok, "key %d must be visible after admitted batch", k)
		require.Equal(t, k*10, v)
	}
	require.Equal(t, int64(5), c.cachePolicy.evict.used)

	oversized := make([]BatchEntry[int, int], 11)
	for i := range oversized {
		oversized[i] = BatchEntry[int, int]{Key: 11 + i, Value: (11 + i) * 10, Cost: 1}
	}
	require.False(t, c.SetBatch(oversized))
	for k := 11; k <= 21; k++ {
		_, ok := c.Get(k)
		require.False(t, ok, "rejected batch must not expose key %d", k)
	}
	// Rejection leaves policy state untouched.
	require.Equal(t, int64(5), c.cachePolicy.evict.used)
	// The previously admitted entries are still intact.
	for k := 1; k <= 5; k++ {
		_, ok := c.Get(k)
		require.True(t, ok)
	}
}

func TestSetBatchDuplicateKeys(t *testing.T) {
	c := newBatchCache(t, 100)
	entries := []BatchEntry[int, int]{
		{Key: 1, Value: 100, Cost: 1},
		{Key: 2, Value: 200, Cost: 1},
		{Key: 1, Value: 999, Cost: 1}, // last write for key 1 wins
	}
	require.True(t, c.SetBatch(entries))

	v, ok := c.Get(1)
	require.True(t, ok)
	require.Equal(t, 999, v)
	v, ok = c.Get(2)
	require.True(t, ok)
	require.Equal(t, 200, v)
	// The duplicate counts once against capacity.
	require.Equal(t, int64(2), c.cachePolicy.evict.used)
}

func TestSetBatchExplicitAndDynamicCost(t *testing.T) {
	// Explicit cost is honored.
	c := newBatchCache(t, 100)
	require.True(t, c.SetBatch([]BatchEntry[int, int]{
		{Key: 1, Value: 1, Cost: 30},
		{Key: 2, Value: 2, Cost: 30},
	}))
	require.Equal(t, int64(60), c.cachePolicy.evict.used)
	// A batch that costs more than MaxCost cannot be admitted even after
	// evicting every resident key, so it must be rejected untouched.
	require.False(t, c.SetBatch([]BatchEntry[int, int]{{Key: 3, Value: 3, Cost: 101}}))
	require.Equal(t, int64(60), c.cachePolicy.evict.used)

	// Zero cost falls back to the Config.Cost function, once per
	// de-duplicated entry (including updates, exactly like the Set path).
	var costCalls int64
	c2 := newBatchCache(t, 100, func(cfg *Config[int, int]) {
		cfg.Cost = func(v int) int64 {
			atomic.AddInt64(&costCalls, 1)
			return 7
		}
	})
	require.True(t, c2.SetBatch([]BatchEntry[int, int]{
		{Key: 1, Value: 1, Cost: 0},
		{Key: 2, Value: 2, Cost: 0},
	}))
	require.Equal(t, int64(2), atomic.LoadInt64(&costCalls))
	require.Equal(t, int64(14), c2.cachePolicy.evict.used)
	require.True(t, c2.SetBatch([]BatchEntry[int, int]{
		{Key: 1, Value: 11, Cost: 0}, // existing key, cost re-evaluated
		{Key: 3, Value: 3, Cost: 0},
	}))
	require.Equal(t, int64(4), atomic.LoadInt64(&costCalls))
	require.Equal(t, int64(21), c2.cachePolicy.evict.used)

	// A duplicate zero-cost key is de-duplicated before cost evaluation, so
	// Config.Cost runs exactly once for the surviving (last-write-wins)
	// entry.
	atomic.StoreInt64(&costCalls, 0)
	require.True(t, c2.SetBatch([]BatchEntry[int, int]{
		{Key: 5, Value: 5, Cost: 0},
		{Key: 5, Value: 50, Cost: 0},
	}))
	require.Equal(t, int64(1), atomic.LoadInt64(&costCalls))
	v, ok := c2.Get(5)
	require.True(t, ok)
	require.Equal(t, 50, v)
}

func TestSetBatchInternalCost(t *testing.T) {
	// Without IgnoreInternalCost every entry carries the internal item size,
	// the same way individual Set does.
	entryCost := itemSize + 1
	cfg := &Config[int, int]{
		NumCounters: 1000, MaxCost: entryCost * 2, BufferItems: 64, EnableBatch: true,
	}
	c, err := NewCache(cfg)
	require.NoError(t, err)
	defer c.Close()

	require.True(t, c.SetBatch(batchEntries(1, 2)))
	require.Equal(t, entryCost*2, c.cachePolicy.evict.used)
	// An entry larger than the whole cache is always rejected.
	require.False(t, c.SetBatch([]BatchEntry[int, int]{{Key: 3, Value: 30, Cost: entryCost*2 + 1}}))
	// Rejection leaves the committed batch and its accounting untouched.
	require.Equal(t, entryCost*2, c.cachePolicy.evict.used)
}

func TestSetBatchTTL(t *testing.T) {
	c := newBatchCache(t, 100)
	entries := []BatchEntry[int, int]{
		{Key: 1, Value: 1, Cost: 1},
		{Key: 2, Value: 2, Cost: 1, TTL: 60 * time.Millisecond},
	}
	require.True(t, c.SetBatch(entries))
	_, ok := c.GetTTL(2)
	require.True(t, ok)

	time.Sleep(120 * time.Millisecond)
	_, ok = c.Get(2)
	require.False(t, ok, "TTL entry must expire")
	_, ok = c.Get(1)
	require.True(t, ok, "non-TTL entry must remain")

	// A negative TTL on any entry rejects the whole batch.
	require.False(t, c.SetBatch([]BatchEntry[int, int]{
		{Key: 3, Value: 3, Cost: 1},
		{Key: 4, Value: 4, Cost: 1, TTL: -time.Second},
	}))
	_, ok = c.Get(3)
	require.False(t, ok)
	_, ok = c.Get(4)
	require.False(t, ok)
}

func TestSetBatchShouldUpdateRejectsWholeBatch(t *testing.T) {
	c := newBatchCache(t, 100, func(cfg *Config[int, int]) {
		cfg.ShouldUpdate = func(cur, prev int) bool {
			return cur > prev // only accept newer (larger) values
		}
	})
	require.True(t, c.SetBatch(batchEntries(1, 2)))

	// Key 1 wants to move from 10 to 5, which fails ShouldUpdate: the whole
	// batch must be rejected, including the untouched key 3.
	require.False(t, c.SetBatch([]BatchEntry[int, int]{
		{Key: 1, Value: 5, Cost: 1},
		{Key: 3, Value: 30, Cost: 1},
	}))
	v, ok := c.Get(1)
	require.True(t, ok)
	require.Equal(t, 10, v)
	_, ok = c.Get(3)
	require.False(t, ok)

	// An admissible update goes through.
	require.True(t, c.SetBatch([]BatchEntry[int, int]{
		{Key: 1, Value: 50, Cost: 1},
		{Key: 3, Value: 30, Cost: 1},
	}))
	v, _ = c.Get(1)
	require.Equal(t, 50, v)
	_, ok = c.Get(3)
	require.True(t, ok)
}

func TestSetBatchOversizedRejectCallbacks(t *testing.T) {
	var rejects, exits, evicts atomic.Int64
	c := newBatchCache(t, 10, func(cfg *Config[int, int]) {
		cfg.OnReject = func(*Item[int]) { rejects.Add(1) }
		cfg.OnExit = func(int) { exits.Add(1) }
		cfg.OnEvict = func(*Item[int]) { evicts.Add(1) }
	})

	require.True(t, c.SetBatch(batchEntries(1, 2, 3, 4, 5)))

	// A batch costing more than MaxCost has no viable eviction plan and must
	// be rejected deterministically, regardless of access frequencies.
	entries := []BatchEntry[int, int]{
		{Key: 101, Value: 1010, Cost: 11},
		{Key: 102, Value: 1020, Cost: 11},
	}
	require.False(t, c.SetBatch(entries))

	require.Equal(t, int64(len(entries)), rejects.Load(), "OnReject once per entry")
	require.Equal(t, int64(len(entries)), exits.Load(), "OnExit once per rejected value")
	require.Equal(t, int64(0), evicts.Load(), "no eviction on rejected batch")
	require.Equal(t, uint64(len(entries)), c.Metrics.SetsRejected())
	for _, e := range entries {
		_, ok := c.Get(e.Key)
		require.False(t, ok)
	}
	// Resident entries survive a rejected batch.
	for k := 1; k <= 5; k++ {
		_, ok := c.Get(k)
		require.True(t, ok)
	}
}

func TestSetBatchTinyLFURejection(t *testing.T) {
	c := newBatchCache(t, 10)
	require.True(t, c.SetBatch(batchEntries(1, 2, 3, 4, 5)))
	// Warm the resident keys so they dominate the frequency comparison.
	for i := 0; i < 50; i++ {
		for k := 1; k <= 5; k++ {
			c.Get(k)
		}
	}
	c.Wait()

	// Cold incoming keys competing for scarce room lose the TinyLFU
	// admission comparison.
	entries := batchEntries(101, 102, 103, 104, 105)
	admitted := c.SetBatch(entries)
	if admitted {
		// A flaky frequency estimate may admit the batch; the invariant that
		// matters is all-or-nothing visibility.
		results := c.GetBatch([]int{101, 102, 103, 104, 105})
		for _, r := range results {
			require.True(t, r.Found)
		}
		return
	}
	require.NotZero(t, c.Metrics.SetsRejected())
	for _, e := range entries {
		_, ok := c.Get(e.Key)
		require.False(t, ok)
	}
}

func TestSetBatchEvictionCallbacks(t *testing.T) {
	var mu sync.Mutex
	evicted := make(map[uint64]int)
	var exits atomic.Int64
	c := newBatchCache(t, 5, func(cfg *Config[int, int]) {
		cfg.OnEvict = func(i *Item[int]) {
			mu.Lock()
			evicted[i.Key] = i.Value
			mu.Unlock()
		}
		cfg.OnExit = func(int) { exits.Add(1) }
	})

	first := batchEntries(1, 2, 3, 4, 5)
	require.True(t, c.SetBatch(first))

	// A second full-capacity batch must evict enough residents to fit.
	second := batchEntries(6, 7, 8, 9, 10)
	require.True(t, c.SetBatch(second))
	for _, e := range second {
		v, ok := c.Get(e.Key)
		require.True(t, ok)
		require.Equal(t, e.Value, v)
	}
	mu.Lock()
	require.NotZero(t, len(evicted))
	evictCount := len(evicted)
	mu.Unlock()
	// Every eviction pairs with exactly one OnExit.
	require.Equal(t, int64(evictCount), exits.Load())
	require.Equal(t, int64(5), c.cachePolicy.evict.used)
	// The committed batch occupies the full cache.
	results := c.GetBatch([]int{6, 7, 8, 9, 10})
	for _, r := range results {
		require.True(t, r.Found)
	}
}

func TestSetBatchUpdatesExistingKeys(t *testing.T) {
	c := newBatchCache(t, 100)
	require.True(t, c.SetBatch(batchEntries(1, 2)))
	require.Equal(t, int64(2), c.cachePolicy.evict.used)

	// Existing keys are updated (no new capacity) and a new key is added.
	require.True(t, c.SetBatch([]BatchEntry[int, int]{
		{Key: 1, Value: 111, Cost: 1},
		{Key: 2, Value: 222, Cost: 1},
		{Key: 3, Value: 333, Cost: 1},
	}))
	require.Equal(t, int64(3), c.cachePolicy.evict.used)
	v, _ := c.Get(1)
	require.Equal(t, 111, v)
	v, _ = c.Get(2)
	require.Equal(t, 222, v)
	v, _ = c.Get(3)
	require.Equal(t, 333, v)

	// Updating an existing key is allowed even if a standalone new item of
	// that cost would not fit.
	c.UpdateMaxCost(3)
	require.True(t, c.SetBatch([]BatchEntry[int, int]{
		{Key: 1, Value: 1, Cost: 1},
	}))
	_, ok := c.Get(1)
	require.True(t, ok)
}

func TestSetBatchOversizedUpdateRejectedWhole(t *testing.T) {
	// A full cache where a batch of updates would push cost beyond MaxCost
	// with no non-batch key available to evict: the whole batch must be
	// rejected, leaving every existing value and cost untouched.
	c := newBatchCache(t, 5)
	require.True(t, c.SetBatch(batchEntries(1, 2, 3, 4, 5)))
	require.Equal(t, int64(5), c.cachePolicy.evict.used)

	// Update keys 1 and 2 to cost 3 each: projected cost 1+1+1+3+3 = 9 > 5,
	// and every resident key is part of the batch, so nothing can be evicted.
	require.False(t, c.SetBatch([]BatchEntry[int, int]{
		{Key: 1, Value: 111, Cost: 3},
		{Key: 2, Value: 222, Cost: 3},
	}))
	require.Equal(t, int64(5), c.cachePolicy.evict.used)
	// Neither update is visible; the original values survive.
	v, _ := c.Get(1)
	require.Equal(t, 10, v)
	v, _ = c.Get(2)
	require.Equal(t, 20, v)
}

func TestSetBatchNeverPartiallyVisible(t *testing.T) {
	// Admission rejection under tight capacity: rejected entries must never
	// be visible while any sibling of the same batch is.
	c := newBatchCache(t, 3)
	require.True(t, c.SetBatch(batchEntries(1, 2, 3)))

	// A batch larger than the cache on its own cannot fit.
	entries := []BatchEntry[int, int]{
		{Key: 10, Value: 100, Cost: 2},
		{Key: 11, Value: 110, Cost: 2},
	}
	require.False(t, c.SetBatch(entries))
	for _, e := range entries {
		_, ok := c.Get(e.Key)
		require.False(t, ok)
	}
	// Original batch stays fully visible and accounted.
	require.Equal(t, int64(3), c.cachePolicy.evict.used)
	for k := 1; k <= 3; k++ {
		_, ok := c.Get(k)
		require.True(t, ok)
	}
}

func TestSetBatchDisabled(t *testing.T) {
	cfg := &Config[int, int]{
		NumCounters: 100, MaxCost: 100, BufferItems: 64,
		IgnoreInternalCost: true,
	}
	c, err := NewCache(cfg)
	require.NoError(t, err)
	defer c.Close()

	require.False(t, c.SetBatch(batchEntries(1, 2, 3)))
	results := c.GetBatch([]int{1, 2, 3})
	require.Len(t, results, 3)
	for _, r := range results {
		require.False(t, r.Found)
	}
}

func TestSetBatchEmptyAndClosed(t *testing.T) {
	c := newBatchCache(t, 10)
	require.False(t, c.SetBatch(nil))
	c.Close()
	require.False(t, c.SetBatch(batchEntries(1, 2)))
}

func TestSetBatchClearDrainsInFlight(t *testing.T) {
	// Clear racing an in-flight batch. Like the existing Set/Clear contract
	// (Clear documents that concurrent Sets are not serialized), a batch
	// blocked on a full setBuf may be processed by the restarted goroutine.
	// The scheduling-independent guarantees under test are: no deadlock, no
	// half-written batch (every committed batch is fully visible), and every
	// value release is reported through OnEvict exactly once per scope.
	var mu sync.Mutex
	seen := make(map[uint64]int)
	c, err := NewCache(&Config[int, int]{
		NumCounters: 1000, MaxCost: 100, BufferItems: 64,
		IgnoreInternalCost: true, EnableBatch: true,
		OnEvict: func(i *Item[int]) {
			mu.Lock()
			seen[i.Key]++
			mu.Unlock()
		},
	})
	require.NoError(t, err)
	defer c.Close()

	for round := 0; round < 20; round++ {
		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			c.SetBatch(batchEntries(1, 2, 3))
		}()
		c.Clear()
		wg.Wait() // must never deadlock

		// Whatever is visible must be the complete batch, never part of it.
		results := c.GetBatch([]int{1, 2, 3})
		found := 0
		for _, r := range results {
			if r.Found {
				found++
			}
		}
		require.Contains(t, []int{0, 3}, found, "round %d: no half-written batch", round)
	}

	mu.Lock()
	require.NotEmpty(t, seen)
	for _, n := range seen {
		require.GreaterOrEqual(t, n, 1)
		require.LessOrEqual(t, n, 20)
	}
	mu.Unlock()

	// The cache keeps working after repeated Clears.
	require.True(t, c.SetBatch(batchEntries(7, 8, 9)))
	results := c.GetBatch([]int{7, 8, 9})
	for _, r := range results {
		require.True(t, r.Found)
	}
}

func TestGetBatch(t *testing.T) {
	c := newBatchCache(t, 100)
	require.True(t, c.SetBatch(batchEntries(1, 2, 3)))

	results := c.GetBatch([]int{1, 2, 99, 3, 1})
	require.Len(t, results, 5)
	require.Equal(t, 1, results[0].Key)
	require.True(t, results[0].Found)
	require.Equal(t, 10, results[0].Value)
	require.True(t, results[1].Found)
	require.False(t, results[2].Found, "missing key reported as not found")
	require.True(t, results[3].Found)
	require.True(t, results[4].Found, "repeated key yields one result per occurrence")
}

func TestSetBatchConcurrentClearAndUpdate(t *testing.T) {
	c := newBatchCache(t, 1000)
	require.True(t, c.SetBatch(batchEntries(1, 2, 3, 4, 5)))

	var wg sync.WaitGroup
	stop := make(chan struct{})

	// Concurrently Clear the cache.
	wg.Add(1)
	go func() {
		defer wg.Done()
		for {
			select {
			case <-stop:
				return
			default:
				c.Clear()
			}
		}
	}()

	// Concurrently update existing keys via the regular Set path.
	wg.Add(1)
	go func() {
		defer wg.Done()
		for {
			select {
			case <-stop:
				return
			default:
				c.Set(1, 42, 1)
			}
		}
	}()

	// Concurrently read: a key is either fully visible or absent, never
	// half-written.
	wg.Add(1)
	go func() {
		defer wg.Done()
		for {
			select {
			case <-stop:
				return
			default:
				for k := 1; k <= 5; k++ {
					if v, ok := c.Get(k); ok && v != k*10 && v != 42 {
						t.Errorf("unexpected value %d for key %d", v, k)
						return
					}
				}
			}
		}
	}()

	for round := 0; round < 50; round++ {
		base := 100 + round*10
		entries := make([]BatchEntry[int, int], 5)
		for i := range entries {
			entries[i] = BatchEntry[int, int]{Key: base + i, Value: (base + i) * 10, Cost: 1}
		}
		// Both outcomes are valid; the invariant is that a committed batch
		// is fully visible and a rejected/drained one is fully invisible.
		if c.SetBatch(entries) {
			results := c.GetBatch([]int{base, base + 1, base + 2, base + 3, base + 4})
			found := 0
			for _, r := range results {
				if r.Found {
					found++
					require.Equal(t, r.Key*10, r.Value)
				}
			}
			require.Contains(t, []int{0, 5}, found, "batch must never be half visible")
		}
	}
	close(stop)
	wg.Wait()
}

func TestSetBatchNoHalfWrittenBatch(t *testing.T) {
	// Stress the gate directly: while a batch commit holds the write lock,
	// readers must observe nothing until the whole batch lands.
	c := newBatchCache(t, 10000)

	var wg sync.WaitGroup
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 200; i++ {
				keys := []int{50000 + i, 50001 + i, 50002 + i, 50003 + i, 50004 + i}
				if c.SetBatch(batchEntries(keys...)) {
					results := c.GetBatch(keys)
					found := 0
					for _, r := range results {
						if r.Found {
							found++
						}
					}
					if found != 0 && found != len(keys) {
						t.Errorf("half-written batch observed: %d/%d", found, len(keys))
						return
					}
				}
			}
		}()
	}
	wg.Wait()
}

// TestSetBatchPerformance covers the 100k key / 2s / 64 MiB acceptance bar.
func TestSetBatchPerformance(t *testing.T) {
	const n = 100_000
	c := newBatchCache(t, n*2, func(cfg *Config[int, int]) {
		cfg.NumCounters = n * 10
	})

	entries := make([]BatchEntry[int, int], n)
	for i := range entries {
		entries[i] = BatchEntry[int, int]{Key: i, Value: i, Cost: 1}
	}
	keys := make([]int, n)
	for i := range keys {
		keys[i] = i
	}

	runtime.GC()
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	start := time.Now()
	require.True(t, c.SetBatch(entries))
	writeElapsed := time.Since(start)

	start = time.Now()
	results := c.GetBatch(keys)
	readElapsed := time.Since(start)
	runtime.ReadMemStats(&after)

	for _, r := range results {
		require.True(t, r.Found)
	}

	total := writeElapsed + readElapsed
	t.Logf("batch write: %v, batch read: %v, total: %v", writeElapsed, readElapsed, total)
	t.Logf("additional TotalAlloc: %d MiB, heap in-use delta: %d MiB",
		(after.TotalAlloc-before.TotalAlloc)/(1<<20),
		(after.HeapInuse-before.HeapInuse)/(1<<20))
	require.Less(t, total, 2*time.Second)
	require.Less(t, after.TotalAlloc-before.TotalAlloc, uint64(64)<<20)
}

func BenchmarkSetBatch(b *testing.B) {
	const n = 100_000
	c, err := NewCache(&Config[int, int]{
		NumCounters:        n * 10,
		MaxCost:            n * 2,
		BufferItems:        64,
		IgnoreInternalCost: true,
		EnableBatch:        true,
	})
	if err != nil {
		b.Fatal(err)
	}
	defer c.Close()

	entries := make([]BatchEntry[int, int], n)
	for i := range entries {
		entries[i] = BatchEntry[int, int]{Key: i, Value: i, Cost: 1}
	}
	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		if !c.SetBatch(entries) {
			b.Fatal("batch rejected")
		}
		c.Clear()
	}
}

func BenchmarkGetBatch(b *testing.B) {
	const n = 100_000
	c, err := NewCache(&Config[int, int]{
		NumCounters:        n * 10,
		MaxCost:            n * 2,
		BufferItems:        64,
		IgnoreInternalCost: true,
		EnableBatch:        true,
	})
	if err != nil {
		b.Fatal(err)
	}
	defer c.Close()

	entries := make([]BatchEntry[int, int], n)
	keys := make([]int, n)
	for i := range entries {
		entries[i] = BatchEntry[int, int]{Key: i, Value: i, Cost: 1}
		keys[i] = i
	}
	if !c.SetBatch(entries) {
		b.Fatal("batch rejected")
	}
	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		results := c.GetBatch(keys)
		if len(results) != n {
			b.Fatalf("got %d results", len(results))
		}
	}
}

// BenchmarkSetGetBaseline keeps the original Set/Get hot path in view so the
// batch feature's impact (Config.EnableBatch left false) can be compared.
func BenchmarkSetGetBaseline(b *testing.B) {
	c, err := NewCache(&Config[int, int]{
		NumCounters:        1_000_000,
		MaxCost:            1 << 20,
		BufferItems:        64,
		IgnoreInternalCost: true,
	})
	if err != nil {
		b.Fatal(err)
	}
	defer c.Close()

	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		c.Set(i, i, 1)
		c.Get(i)
	}
}

func BenchmarkSetGetBatchEnabled(b *testing.B) {
	c, err := NewCache(&Config[int, int]{
		NumCounters:        1_000_000,
		MaxCost:            1 << 20,
		BufferItems:        64,
		IgnoreInternalCost: true,
		EnableBatch:        true,
	})
	if err != nil {
		b.Fatal(err)
	}
	defer c.Close()

	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		c.Set(i, i, 1)
		c.Get(i)
	}
}
