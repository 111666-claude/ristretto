/*
 * SPDX-FileCopyrightText: © 2017-2025 Istari Digital, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */

package ristretto

import (
	"sync"
	"sync/atomic"
	"unsafe"
)

// EventKind identifies the cache operation that produced an Event.
type EventKind uint8

const (
	// EventSet is recorded when a Set (new item or update) is processed and
	// admitted by the policy.
	EventSet EventKind = iota + 1
	// EventReject is recorded when a Set is refused by the admission policy.
	EventReject
	// EventEvict is recorded whenever an item leaves the cache (eviction for
	// capacity, TTL expiry, Clear or Close).
	EventEvict
	// EventGetHit is recorded for a Get that found a live item.
	EventGetHit
	// EventGetMiss is recorded for a Get that did not find a live item.
	EventGetMiss
	// EventClear is recorded once per Clear (including the implicit Clear run
	// by Close), after the per-item EventEvict records of that clear.
	EventClear
)

// String returns a stable, human-readable name for the event kind.
func (k EventKind) String() string {
	switch k {
	case EventSet:
		return "set"
	case EventReject:
		return "reject"
	case EventEvict:
		return "evict"
	case EventGetHit:
		return "get-hit"
	case EventGetMiss:
		return "get-miss"
	case EventClear:
		return "clear"
	default:
		return "unknown"
	}
}

// Event is a single entry in the bounded event trajectory. It never contains
// the key or the value themselves, only derived metadata, so enabling tracing
// cannot pin user data in memory.
type Event struct {
	// Seq is the monotonically increasing sequence number of the retained
	// event, starting at 1 for the first retained event. Because the ring keeps
	// its oldest entries, retained events always form a contiguous prefix
	// (1, 2, 3, ...); records lost to overflow are counted separately in
	// Cache.EventsDropped rather than leaving gaps here.
	Seq uint64
	// KeyHash is the primary hash of the key the operation targeted.
	KeyHash uint64
	// Cost is the cost associated with the operation. For Set/Reject it is the
	// cost the policy evaluated (including the internal storage cost unless
	// IgnoreInternalCost is set), for Evict it is the cost the stored item was
	// charged, and for Get/Clear events it is zero.
	Cost int64
	// Kind identifies the operation that produced the event.
	Kind EventKind
}

// defaultEventCapacity is the number of events retained when tracing is
// enabled without an explicit capacity. Slots are cache-line padded, so the
// ring occupies about 4 MiB and stays within the additional-memory budget.
const defaultEventCapacity = 1 << 16

// eventSlotSize is the padded size of one ring cell. Cells are aligned to a
// cache line so concurrent producers touching neighboring cells do not bounce
// the same line between cores.
const eventSlotSize = 64

// eventSlot is one cell in the lock-free ring. state is a Vyukov-style
// sequence/generation counter: it equals the cell's enqueue position while
// free, position+1 while it holds a published event, and is re-armed by the
// consumer after draining.
type eventSlot struct {
	state atomic.Uint64
	event Event
	_     [eventSlotSize - 8 - unsafe.Sizeof(Event{})]byte
}

// eventTracer is a bounded lock-free multi-producer, single-consumer ring
// buffer (a Vyukov MPMC queue specialized for one consumer).
//
// Producers claim a cell with a compare-and-swap on the enqueue cursor and
// publish by flipping the cell's sequence, so the record path needs no mutex
// and never allocates. When every cell is occupied (a slow or absent
// consumer), the record is dropped and counted in dropped without waiting, so
// tracing can never block the cache's data path. Because dropped records do
// not consume a cell, retained events are the oldest history and come out in
// exactly the order they were recorded.
//
// The zero value is not usable; create one with newEventTracer.
type eventTracer struct {
	slots []eventSlot
	mask  uint64
	// enqPos is the next enqueue position. Only retained records advance it.
	enqPos atomic.Uint64
	// deqPos is the next position to be drained.
	deqPos atomic.Uint64
	// dropped counts record attempts lost because the ring was full.
	dropped atomic.Uint64

	// drainMu serializes consumers. The record path never takes this lock.
	drainMu sync.Mutex
}

// newEventTracer creates a tracer retaining up to capacity events. A zero or
// negative capacity selects the default; any other value is rounded up to the
// next power of two.
func newEventTracer(capacity int) *eventTracer {
	if capacity < 1 {
		capacity = defaultEventCapacity
	}
	cap := 1
	for cap < capacity {
		cap <<= 1
	}
	t := &eventTracer{
		slots: make([]eventSlot, cap),
		mask:  uint64(cap - 1),
	}
	// Arm every cell with its initial enqueue sequence.
	for i := range t.slots {
		t.slots[i].state.Store(uint64(i))
	}
	return t
}

// record tries to retain an event carrying the next monotonic sequence number.
// It never blocks on user code and never allocates: when the ring is full the
// record is dropped and the overflow counter advances. A nil tracer is a
// no-op so call sites can invoke it unconditionally.
func (t *eventTracer) record(kind EventKind, keyHash uint64, cost int64) {
	if t == nil {
		return
	}
	pos := t.enqPos.Load()
	for {
		cell := &t.slots[pos&t.mask]
		diff := int64(cell.state.Load()) - int64(pos)
		switch {
		case diff == 0:
			// The cell is free and this position is ours; try to claim it.
			if t.enqPos.CompareAndSwap(pos, pos+1) {
				cell.event = Event{Seq: pos + 1, KeyHash: keyHash, Cost: cost, Kind: kind}
				// Publish: any consumer observing this sequence sees the payload.
				cell.state.Store(pos + 1)
				return
			}
			// Lost the race; reload the current position and retry.
			pos = t.enqPos.Load()
		case diff < 0:
			// Ring is full. Drop without advancing enqPos, so the retained
			// window stays the oldest prefix, and return immediately.
			t.dropped.Add(1)
			return
		default:
			// Another producer moved the cursor; catch up.
			pos = t.enqPos.Load()
		}
	}
}

// collect walks the published cells from deqPos. When consume is true each
// cell is re-armed and deqPos advances (drain); otherwise the cells stay
// retained (snapshot). Output is in record order with no gaps.
func (t *eventTracer) collect(consume bool) []Event {
	t.drainMu.Lock()
	defer t.drainMu.Unlock()

	pos := t.deqPos.Load()
	frontier := t.enqPos.Load()
	var out []Event
	for pos < frontier {
		cell := &t.slots[pos&t.mask]
		diff := int64(cell.state.Load()) - int64(pos+1)
		if diff < 0 {
			// No published cell here yet; the retained prefix ends.
			break
		}
		out = append(out, cell.event)
		if consume {
			// Re-arm the cell for the lap capacity positions later.
			cell.state.Store(pos + uint64(len(t.slots)))
			pos++
			t.deqPos.Store(pos)
		} else {
			pos++
		}
	}
	return out
}

// drain removes and returns all currently retained events, ordered by sequence
// number (oldest first). The returned slice is owned by the caller and is not
// reused by the tracer. A nil tracer returns nil.
func (t *eventTracer) drain() []Event {
	if t == nil {
		return nil
	}
	return t.collect(true)
}

// snapshot returns a copy of the retained events without removing them.
func (t *eventTracer) snapshot() []Event {
	if t == nil {
		return nil
	}
	return t.collect(false)
}

// droppedCount returns the number of record attempts discarded because the
// ring buffer was full (typically because DrainEvents was not called often
// enough).
func (t *eventTracer) droppedCount() uint64 {
	if t == nil {
		return 0
	}
	return t.dropped.Load()
}

// capacity returns the maximum number of events the tracer retains.
func (t *eventTracer) capacity() int {
	if t == nil {
		return 0
	}
	return len(t.slots)
}
