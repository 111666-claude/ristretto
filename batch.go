/*
 * SPDX-FileCopyrightText: © 2017-2025 Istari Digital, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */

package ristretto

import "time"

// BatchEntry is a single key/value pair handed to Cache.SetBatch.
type BatchEntry[K Key, V any] struct {
	Key   K
	Value V
	// Cost is the storage cost of the entry. A zero cost makes the cache
	// evaluate the cost through the Config.Cost function, the same as Set.
	Cost int64
	// TTL is the time-to-live of the entry. Zero means the entry never
	// expires. A negative TTL invalidates the whole batch.
	TTL time.Duration
}

// BatchResult is the outcome of a single key lookup in Cache.GetBatch.
type BatchResult[K Key, V any] struct {
	Key   K
	Value V
	Found bool
}

// batchRequest is the internal, in-flight representation of an atomic batch
// write. It travels through setBuf as a single Item with flag == itemBatch so
// that it is serialized with every other write and can be drained by Clear.
type batchRequest[V any] struct {
	// items is the de-duplicated set of entries to commit, already hashed and
	// cost-finalized. The backing array is a single allocation.
	items []Item[V]
	done  chan struct{}
	// accepted is set by processBatch before done is closed.
	accepted bool
}

// SetBatch atomically writes a group of key/value pairs. The batch is
// admitted or rejected as a whole:
//
//   - On success, every entry is visible to subsequent Get/GetBatch calls.
//   - On rejection, no entry is visible and no policy state changes; the
//     configured OnReject (and thus OnExit) callback runs once per entry.
//
// Duplicate keys inside the batch are de-duplicated by their hashed key and
// the last entry for a key wins, matching the last-write-wins semantics of
// repeated Set calls. Explicit costs are honored per entry; a zero cost falls
// back to the Config.Cost function, again matching Set. A negative TTL on any
// entry rejects the whole batch.
//
// SetBatch is synchronous: on return the batch has either been committed or
// rejected, so a follow-up Wait() is not required. It returns false when the
// cache is closed, when batching is disabled (Config.EnableBatch), when the
// input is empty, or when the admission policy rejects the batch.
func (c *Cache[K, V]) SetBatch(entries []BatchEntry[K, V]) bool {
	if c == nil || c.isClosed.Load() || !c.batchEnabled || len(entries) == 0 {
		return false
	}

	// One backing array for every de-duplicated entry, instead of one heap
	// allocation per entry.
	items := make([]Item[V], 0, len(entries))
	// index maps a hashed key to its position in items, for last-write-wins
	// de-duplication.
	index := make(map[uint64]int, len(entries))
	for _, be := range entries {
		if be.TTL < 0 {
			// A negative TTL means "discard this value". Discarding part of a
			// batch would break all-or-nothing, so reject the whole batch
			// before any value is handed over to the cache.
			return false
		}
		var expiration time.Time
		if be.TTL > 0 {
			expiration = time.Now().Add(be.TTL)
		}
		keyHash, conflictHash := c.keyToHash(be.Key)
		next := Item[V]{
			Key:        keyHash,
			Conflict:   conflictHash,
			Value:      be.Value,
			Cost:       be.Cost,
			Expiration: expiration,
		}
		if pos, ok := index[keyHash]; ok {
			// The replaced value never entered the cache, so it gets no exit
			// callback.
			items[pos] = next
		} else {
			index[keyHash] = len(items)
			items = append(items, next)
		}
	}

	// Finalize costs once per surviving entry, exactly like processItems
	// does for individual Sets. Doing this after de-duplication ensures a
	// zero cost on the winning entry is still evaluated through Config.Cost.
	for i := range items {
		if items[i].Cost == 0 && c.cost != nil {
			items[i].Cost = c.cost(items[i].Value)
		}
		if !c.ignoreInternalCost {
			items[i].Cost += itemSize
		}
	}

	req := &batchRequest[V]{
		items: items,
		done:  make(chan struct{}),
	}
	// A single enqueue entry makes the whole batch indivisible with respect
	// to processItems, Clear and Close. The send blocks under contention
	// instead of silently dropping part of the batch.
	c.setBuf <- &Item[V]{flag: itemBatch, batch: req}
	<-req.done
	return req.accepted
}

// GetBatch performs a consistent snapshot read of the given keys: it holds the
// batch read gate for the whole lookup loop, so the returned set reflects the
// state either before or after a concurrent commit, never a half-written
// batch. Repeated keys yield one result per occurrence. It returns one
// zero-valued, Found=false result per key when the cache is closed or
// batching is disabled.
func (c *Cache[K, V]) GetBatch(keys []K) []BatchResult[K, V] {
	results := make([]BatchResult[K, V], len(keys))
	if c == nil || c.isClosed.Load() || !c.batchEnabled {
		return results
	}
	c.batchGate.RLock()
	defer c.batchGate.RUnlock()
	for i, key := range keys {
		keyHash, conflictHash := c.keyToHash(key)
		c.getBuf.Push(keyHash)
		value, found := c.storedItems.Get(keyHash, conflictHash)
		if found {
			c.Metrics.add(hit, keyHash, 1)
		} else {
			c.Metrics.add(miss, keyHash, 1)
		}
		results[i] = BatchResult[K, V]{Key: key, Value: value, Found: found}
	}
	return results
}

// processBatch runs on the processItems goroutine and applies a single batch
// request. All admission decisions happen before any state is mutated, so
// every rejection leaves the cache untouched.
func (c *Cache[K, V]) processBatch(req *batchRequest[V]) {
	defer close(req.done)
	items := req.items

	// All-or-nothing pre-check against the store's update gate. This only
	// reads state; nothing is mutated on rejection.
	for i := range items {
		if !c.storedItems.CheckShouldUpdate(items[i].Key, items[i].Conflict, items[i].Value) {
			c.rejectBatch(items)
			return
		}
	}

	// Dry-run the admission/eviction policy. AddBatch mutates policy state
	// only after a complete eviction plan exists.
	newKeys, victims, admitted := c.cachePolicy.AddBatch(items)
	if !admitted {
		c.rejectBatch(items)
		return
	}

	// Commit phase. The write lock holds GetBatch snapshots off until every
	// entry is stored, making the batch fully visible or not visible at all.
	c.batchGate.Lock()
	defer c.batchGate.Unlock()
	for _, victim := range victims {
		victim.Conflict, victim.Value = c.storedItems.Del(victim.Key, 0)
	}
	for i := range items {
		c.storedItems.Set(&items[i])
	}

	// Callbacks run outside the gate so user code can't block readers.
	for _, victim := range victims {
		c.onEvict(victim)
	}
	for _, key := range newKeys {
		c.Metrics.add(keyAdd, key, 1)
	}
	req.accepted = true
}

// rejectBatch reports the rejection through metrics and the configured
// callbacks, once per entry. onReject also runs OnExit for each value.
func (c *Cache[K, V]) rejectBatch(items []Item[V]) {
	for i := range items {
		c.Metrics.add(rejectSets, items[i].Key, 1)
		c.onReject(&items[i])
	}
}
