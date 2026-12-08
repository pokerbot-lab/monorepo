package neural

import (
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"pokerlab/internal/wire"
)

func TestBatcherVersionsAndCoalescing(t *testing.T) {
	var processed atomic.Int64
	b := NewBatcher(context.Background(), Config{BatchSize: 16, QueueSize: 16, MaxWait: time.Millisecond, CacheBytes: 10000},
		func(_ context.Context, model *wire.Model, rows [][]byte) ([]Vector, error) {
			processed.Add(int64(len(rows)))
			out := make([]Vector, len(rows))
			for i := range out {
				out[i][0] = float32(model.Id[0])
			}
			return out, nil
		})
	defer b.Close()
	m := &wire.Model{Id: "a", Head: "advantage"}
	var wg sync.WaitGroup
	for range 64 {
		wg.Go(func() {
			p, err := b.Predict(context.Background(), m, []byte("state"))
			if err != nil || p[0] != 'a' {
				t.Errorf("unexpected prediction %v, %v", p, err)
			}
		})
	}
	wg.Wait()
	if processed.Load() != 1 {
		t.Fatalf("duplicate inference: %d inputs", processed.Load())
	}
	p, err := b.Predict(context.Background(), &wire.Model{Id: "b", Head: m.Head}, []byte("state"))
	if err != nil || p[0] != 'b' || processed.Load() != 2 {
		t.Fatal("stale checkpoint result")
	}
}

func TestBatcherDoesNotCacheErrors(t *testing.T) {
	n := 0
	b := NewBatcher(context.Background(), Config{BatchSize: 1, QueueSize: 1, MaxWait: time.Millisecond, CacheBytes: 10000},
		func(context.Context, *wire.Model, [][]byte) ([]Vector, error) {
			n++
			if n == 1 {
				return nil, errors.New("temporary error")
			}
			return []Vector{{1}}, nil
		})
	defer b.Close()
	m := &wire.Model{Id: "a", Head: "policy"}
	if _, err := b.Predict(context.Background(), m, nil); err == nil {
		t.Fatal("missing error")
	}
	if p, err := b.Predict(context.Background(), m, nil); err != nil || p[0] != 1 {
		t.Fatalf("retry got %v, %v", p, err)
	}
}

func TestBatcherSplitsLargePayloadBeforeRPC(t *testing.T) {
	obs := make([]byte, maxBatchObservationBytes/2-8)
	q := &modelQueue{}
	for range 3 {
		q.add(&flight{observation: obs, created: time.Now()}, 2048)
	}
	if len(q.batches) != 2 || len(q.batches[0].rows) != 2 || len(q.batches[1].rows) != 1 ||
		q.batches[0].bytes > maxBatchObservationBytes {
		t.Fatal("batch did not obey the byte limit")
	}
}

func TestBatcherFillsIndependentModelWindows(t *testing.T) {
	type result struct {
		id string
		n  int
	}
	results := make(chan result, 4)
	b := NewBatcher(t.Context(), Config{BatchSize: 2, QueueSize: 4, MaxWait: time.Minute},
		func(_ context.Context, m *wire.Model, rows [][]byte) ([]Vector, error) {
			results <- result{m.Id, len(rows)}
			return make([]Vector, len(rows)), nil
		})
	defer b.Close()
	submit := func(id string) {
		b.ch <- &flight{model: &wire.Model{Id: id}, observation: []byte{1}, done: make(chan struct{}), created: time.Now()}
	}
	submit("A")
	submit("B")
	submit("B")
	receive := func(want result) {
		t.Helper()
		select {
		case got := <-results:
			if got != want {
				t.Fatalf("got %+v, want %+v", got, want)
			}
		case <-time.After(2 * time.Second):
			t.Fatal("a full model batch was delayed by an incomplete batch from another checkpoint")
		}
	}
	receive(result{"B", 2})
	submit("A")
	receive(result{"A", 2})
}

func TestExpiredSparseModelIsNotStarvedByFullBatch(t *testing.T) {
	now := time.Now()
	sparse, busy := batchKey{id: "sparse"}, batchKey{id: "busy"}
	q := map[batchKey]*modelQueue{sparse: {}, busy: {}}
	q[sparse].add(&flight{created: now.Add(-20 * time.Millisecond)}, 2)
	q[busy].add(&flight{created: now}, 2)
	q[busy].add(&flight{created: now}, 2)
	if d := nextBatch(q, Config{BatchSize: 2, MaxWait: time.Millisecond}, now); !d.ready || d.key != sparse {
		t.Fatal("expired sparse stream was starved")
	}
}

func TestBatchPriorityLetsOldPartialFillButBoundsBypasses(t *testing.T) {
	now := time.Now()
	sparse, busy := batchKey{id: "sparse"}, batchKey{id: "busy"}
	q := map[batchKey]*modelQueue{sparse: {}, busy: {}}
	cfg := Config{BatchSize: LargeBatchRows, MaxWait: time.Millisecond}
	old := &flight{created: now.Add(-20 * time.Millisecond)}
	q[sparse].add(old, cfg.BatchSize)
	for range 3 * LargeBatchRows {
		q[busy].add(&flight{created: now}, cfg.BatchSize)
	}
	if d := nextBatch(q, cfg, now); !d.ready || d.key != sparse || d.displaced != nil {
		t.Fatal("legacy scheduling did not choose the old partial")
	}
	cfg.PreferLarge = true
	for range maxBatchBypasses {
		d := nextBatch(q, cfg, now)
		if !d.ready || d.key != busy || d.displaced != &q[sparse].batches[0] {
			t.Fatal("eligible large batch should bypass the old partial")
		}
		d.displaced.bypasses++
		q[busy].batches = q[busy].batches[1:]
	}
	if d := nextBatch(q, cfg, now); !d.ready || d.key != sparse || d.displaced != nil {
		t.Fatal("old partial was starved by large batches")
	}
}

func TestBatchPriorityDoesNotWaitForUnreadyLargeBatch(t *testing.T) {
	now := time.Now()
	sparse, busy := batchKey{id: "sparse"}, batchKey{id: "busy"}
	cfg := Config{BatchSize: 2 * LargeBatchRows, MaxWait: time.Millisecond, PreferLarge: true}
	q := map[batchKey]*modelQueue{sparse: {}, busy: {}}
	q[sparse].add(&flight{created: now.Add(-time.Second)}, cfg.BatchSize)
	for range LargeBatchRows {
		q[busy].add(&flight{created: now}, cfg.BatchSize)
	}
	if d := nextBatch(q, cfg, now); !d.ready || d.key != sparse || d.displaced != nil {
		t.Fatal("priority delayed a ready batch for a batch still collecting rows")
	}
}

func TestBatchPriorityDoesNotBypassByteSealedBatch(t *testing.T) {
	now := time.Now()
	sparse, busy := batchKey{id: "sparse"}, batchKey{id: "busy"}
	cfg := Config{BatchSize: LargeBatchRows, MaxWait: time.Millisecond, PreferLarge: true}
	q := map[batchKey]*modelQueue{sparse: {}, busy: {}}
	obs := make([]byte, maxBatchObservationBytes/2)
	for range 2 {
		q[sparse].add(&flight{observation: obs, created: now.Add(-2 * time.Millisecond)}, cfg.BatchSize)
	}
	for range LargeBatchRows {
		q[busy].add(&flight{created: now}, cfg.BatchSize)
	}
	if d := nextBatch(q, cfg, now); !d.ready || d.key != sparse || d.displaced != nil {
		t.Fatal("priority displaced a batch sealed by the byte limit")
	}
}
