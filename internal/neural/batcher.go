package neural

import (
	"container/list"
	"context"
	"crypto/sha256"
	"fmt"
	"math"
	"sync"
	"sync/atomic"
	"time"

	"pokerlab/internal/poker"
	"pokerlab/internal/wire"
)

type Vector = [poker.ActionCount]float32

type Predictor interface {
	Predict(context.Context, *wire.Model, []byte) (Vector, error)
}

type PredictFunc func(context.Context, *wire.Model, []byte) (Vector, error)

func (f PredictFunc) Predict(ctx context.Context, model *wire.Model, observation []byte) (Vector, error) {
	return f(ctx, model, observation)
}

type InferenceFunc func(context.Context, *wire.Model, [][]byte) ([]Vector, error)

type Config struct {
	BatchSize   int
	QueueSize   int
	MaxWait     time.Duration
	CacheBytes  int
	PreferLarge bool
}

type Stats struct {
	Hits          uint64  `json:"hits"`
	Coalesced     uint64  `json:"coalesced"`
	Misses        uint64  `json:"misses"`
	Batches       uint64  `json:"batches"`
	Queries       uint64  `json:"neural_queries"`
	CacheEntries  int     `json:"cache_entries"`
	CacheBytes    int     `json:"cache_estimated_bytes"`
	MeanBatchSize float64 `json:"mean_batch_size"`
	MaxBatchSize  uint64  `json:"max_batch_size"`
	LargeBatches  uint64  `json:"batches_ge_1024"`
	LargeRows     uint64  `json:"rows_in_batches_ge_1024"`
	QueueP95MS    int     `json:"queue_p95_ms_bucket"`
}

type flight struct {
	key         [32]byte
	model       *wire.Model
	observation []byte
	created     time.Time
	done        chan struct{}
	result      Vector
	err         error
}

type entry struct {
	key [32]byte
	val Vector
}

const entryBytes = 200                    // Conservative per-entry estimate including map and LRU overhead.
const maxBatchObservationBytes = 12 << 20 // Leave room for protobuf framing under the 16 MiB RPC limit.

var latencyBuckets = [...]int{1, 2, 5, 10, 20, 50, 100, 250, 500, 1000, 5000}

type Batcher struct {
	cfg                                       Config
	ctx                                       context.Context
	cancel                                    context.CancelFunc
	ch                                        chan *flight
	infer                                     InferenceFunc
	mu                                        sync.Mutex
	cache                                     map[[32]byte]*list.Element
	lru                                       list.List
	active                                    map[[32]byte]*flight
	hits, coalesced, misses, batches, queries atomic.Uint64
	priorityBypasses                          atomic.Uint64
	peakBatch                                 atomic.Uint64
	largeBatches, largeRows                   atomic.Uint64
	window                                    atomic.Pointer[InferenceWindow]
	latency                                   [len(latencyBuckets)]atomic.Uint64
}

func NewBatcher(ctx context.Context, cfg Config, infer InferenceFunc) *Batcher {
	ctx, cancel := context.WithCancel(ctx)
	b := &Batcher{
		cfg: cfg, ctx: ctx, cancel: cancel, ch: make(chan *flight, cfg.QueueSize),
		infer: infer, cache: make(map[[32]byte]*list.Element), active: make(map[[32]byte]*flight),
	}
	go b.run()
	return b
}

func (b *Batcher) Close() { b.cancel() }

func (b *Batcher) Predict(ctx context.Context, model *wire.Model, observation []byte) (Vector, error) {
	if model.GetHead() == "value" && model.GetExactBlindClock() {
		return Vector{}, fmt.Errorf("Value does not use obs-v2")
	}
	if len(observation) > maxBatchObservationBytes-8 {
		return Vector{}, fmt.Errorf("inference observation exceeds RPC payload limit")
	}
	if err := ctx.Err(); err != nil {
		return Vector{}, err
	}
	if err := b.ctx.Err(); err != nil {
		return Vector{}, err
	}
	f := &flight{model: model, observation: observation, created: time.Now(), done: make(chan struct{})}
	if b.cfg.CacheBytes > 0 {
		h := sha256.New()
		version := poker.ObservationVersion
		if model.Head == "value" {
			version = poker.BoundaryVersion
		} else if model.ExactBlindClock {
			version = poker.ExactClockObservationVersion
		}
		h.Write([]byte(version + "\x00" + model.Id + "\x00" + model.Head + "\x00" + model.ProfileId + "\x00"))
		if model.StableAdvantageInference {
			h.Write([]byte("stable-advantage-inference-v1\x00"))
		}
		h.Write(observation)
		h.Sum(f.key[:0])
		b.mu.Lock()
		if el := b.cache[f.key]; el != nil {
			b.lru.MoveToFront(el)
			out := el.Value.(entry).val
			b.hits.Add(1)
			b.mu.Unlock()
			return out, nil
		}
		if prev := b.active[f.key]; prev != nil {
			b.coalesced.Add(1)
			b.mu.Unlock()
			return b.await(ctx, prev)
		}
		b.active[f.key] = f
		b.mu.Unlock()
	}
	b.misses.Add(1)
	select {
	case b.ch <- f:
		return b.await(ctx, f)
	case <-ctx.Done():
		b.finish(f, Vector{}, ctx.Err())
		return Vector{}, ctx.Err()
	case <-b.ctx.Done():
		b.finish(f, Vector{}, b.ctx.Err())
		return Vector{}, b.ctx.Err()
	}
}

func (b *Batcher) await(ctx context.Context, f *flight) (Vector, error) {
	select {
	case <-f.done:
		return f.result, f.err
	case <-ctx.Done():
		return Vector{}, ctx.Err()
	case <-b.ctx.Done():
		return Vector{}, b.ctx.Err()
	}
}

func (b *Batcher) finish(f *flight, v Vector, err error) {
	if b.cfg.CacheBytes > 0 {
		b.mu.Lock()
		delete(b.active, f.key)
		if err == nil && b.cfg.CacheBytes >= entryBytes {
			b.cache[f.key] = b.lru.PushFront(entry{f.key, v})
			for len(b.cache)*entryBytes > b.cfg.CacheBytes {
				el := b.lru.Back()
				delete(b.cache, el.Value.(entry).key)
				b.lru.Remove(el)
			}
		}
		b.mu.Unlock()
	}
	f.result, f.err = v, err
	close(f.done)
}

func (b *Batcher) run() {
	// Keep collecting per checkpoint while the single Python worker is
	// executing a batch. Do not fill a global window and split it afterward.
	work := make(chan []*flight)
	go func() {
		for batch := range work {
			b.sendBatch(batch)
		}
	}()
	defer close(work)
	timer := time.NewTimer(time.Hour)
	timer.Stop()
	defer timer.Stop()
	queues := make(map[batchKey]*modelQueue)
	queued, limit := 0, max(1, b.cfg.BatchSize, b.cfg.QueueSize)
	enqueue := func(f *flight) {
		id := batchKey{f.model.Id, f.model.Head, f.model.ProfileId, f.model.ExactBlindClock, f.model.StableAdvantageInference}
		q := queues[id]
		if q == nil {
			q = &modelQueue{}
			queues[id] = q
		}
		q.add(f, b.cfg.BatchSize)
		queued++
	}
	for b.ctx.Err() == nil {
		// Requests already posted to the input should fill a batch before a
		// timer flushes a partial one.
	drain:
		for queued < limit {
			select {
			case f := <-b.ch:
				enqueue(f)
			default:
				break drain
			}
		}
		dispatch := nextBatch(queues, b.cfg, time.Now())
		var sleep <-chan time.Time
		var out chan []*flight
		var batch []*flight
		if dispatch.ready {
			out, batch = work, queues[dispatch.key].batches[0].rows
		} else if !dispatch.deadline.IsZero() {
			timer.Reset(time.Until(dispatch.deadline))
			sleep = timer.C
		}
		input := b.ch
		if queued >= limit {
			input = nil
		}
		select {
		case f := <-input:
			enqueue(f)
		case out <- batch:
			if dispatch.displaced != nil {
				dispatch.displaced.bypasses++
				b.priorityBypasses.Add(1)
			}
			q := queues[dispatch.key]
			q.batches[0] = pendingBatch{}
			q.batches = q.batches[1:]
			queued -= len(batch)
			if len(q.batches) == 0 {
				delete(queues, dispatch.key)
			}
		case <-sleep:
		case <-b.ctx.Done():
			return
		}
		timer.Stop()
	}
}

func (b *Batcher) sendBatch(batch []*flight) {
	rows := make([][]byte, len(batch))
	for i, f := range batch {
		rows[i] = f.observation
		ms, bucket := time.Since(f.created).Milliseconds(), len(latencyBuckets)-1
		for j, upper := range latencyBuckets {
			if ms <= int64(upper) {
				bucket = j
				break
			}
		}
		b.latency[bucket].Add(1)
	}
	b.batches.Add(1)
	size := uint64(len(rows))
	for n := b.peakBatch.Load(); size > n && !b.peakBatch.CompareAndSwap(n, size); n = b.peakBatch.Load() {
	}
	b.queries.Add(uint64(len(rows)))
	if size >= LargeBatchRows {
		b.largeBatches.Add(1)
		b.largeRows.Add(size)
	}
	if w := b.window.Load(); w != nil {
		m := batch[0].model
		w.record(batchKey{m.Id, m.Head, m.ProfileId, m.ExactBlindClock, m.StableAdvantageInference}, len(rows))
	}
	ctx, cancel := context.WithTimeout(b.ctx, time.Minute)
	out, err := b.infer(ctx, batch[0].model, rows)
	cancel()
	if err == nil && len(out) != len(rows) {
		err = fmt.Errorf("received %d predictions for %d observations", len(out), len(rows))
	}
	for i, f := range batch {
		var value Vector
		rowErr := err
		if err == nil {
			value = out[i]
			for _, v := range value {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					rowErr = fmt.Errorf("nonfinite prediction")
					break
				}
			}
		}
		b.finish(f, value, rowErr)
	}
}

func (b *Batcher) Stats() Stats {
	b.mu.Lock()
	entries := len(b.cache)
	b.mu.Unlock()
	s := Stats{Hits: b.hits.Load(), Coalesced: b.coalesced.Load(), Misses: b.misses.Load(),
		Batches: b.batches.Load(), MaxBatchSize: b.peakBatch.Load(), Queries: b.queries.Load(),
		LargeBatches: b.largeBatches.Load(), LargeRows: b.largeRows.Load(),
		CacheEntries: entries, CacheBytes: entries * entryBytes}
	if s.Batches > 0 {
		s.MeanBatchSize = float64(s.Queries) / float64(s.Batches)
	}
	if s.Queries > 0 {
		q := (s.Queries*95 + 99) / 100
		var sum uint64
		for i, c := range latencyBuckets {
			sum += b.latency[i].Load()
			if sum >= q {
				s.QueueP95MS = c
				break
			}
		}
	}
	return s
}
