package neural

import (
	"cmp"
	"slices"
	"sync"
	"time"
)

const LargeBatchRows = 1024

type ModelWorkload struct {
	ModelID        string `json:"model_id"`
	Head           string `json:"head"`
	ProfileID      string `json:"profile_id,omitempty"`
	Batches        uint64 `json:"batches"`
	Queries        uint64 `json:"queries"`
	LargeRows      uint64 `json:"rows_in_batches_ge_1024"`
	PeakBatch      int    `json:"max_batch_size"`
	MedianRowBatch int    `json:"query_weighted_median_batch_size"`
}

type Workload struct {
	Batches          uint64          `json:"batches"`
	Queries          uint64          `json:"queries"`
	CacheHits        uint64          `json:"cache_hits"`
	Coalesced        uint64          `json:"coalesced"`
	LargeRows        uint64          `json:"rows_in_batches_ge_1024"`
	PeakBatch        int             `json:"max_batch_size"`
	MedianRowBatch   int             `json:"query_weighted_median_batch_size"`
	QueueP95MS       int             `json:"queue_p95_ms_bucket,omitempty"`
	PriorityBypasses uint64          `json:"priority_bypasses,omitempty"`
	Models           []ModelWorkload `json:"models,omitempty"`
	Timeline         *BatchTimeline  `json:"timeline,omitempty"`
}

// Report a bounded number of wall-clock bins, including empty ones. A long
// benchmark still has whole-stage totals even if the timeline is truncated.
const maxInferenceIntervals = 120

type BatchTimeline struct {
	IntervalMS int64               `json:"interval_ms"`
	DurationMS int64               `json:"duration_ms"`
	Intervals  []InferenceInterval `json:"intervals"`
	Truncated  bool                `json:"truncated,omitempty"`
}

type InferenceInterval struct {
	Batches   uint64 `json:"batches"`
	Queries   uint64 `json:"queries"`
	LargeRows uint64 `json:"rows_in_batches_ge_1024"`
	PeakBatch int    `json:"max_batch_size"`
}

type batchTimeline struct {
	start time.Time
	step  time.Duration
	BatchTimeline
}

func (t *batchTimeline) record(at time.Time, size int) {
	idx := at.Sub(t.start) / t.step
	if idx < 0 {
		return
	}
	if idx >= maxInferenceIntervals {
		t.Truncated = true
		return
	}
	if n := int(idx) + 1 - len(t.Intervals); n > 0 {
		t.Intervals = append(t.Intervals, make([]InferenceInterval, n)...)
	}
	slot := &t.Intervals[idx]
	slot.Batches++
	slot.Queries += uint64(size)
	if size >= LargeBatchRows {
		slot.LargeRows += uint64(size)
	}
	slot.PeakBatch = max(slot.PeakBatch, size)
}

func (t *batchTimeline) snapshot(at time.Time) BatchTimeline {
	report := t.BatchTimeline
	elapsed := at.Sub(t.start)
	report.DurationMS = elapsed.Milliseconds()
	bins := elapsed / t.step
	if elapsed%t.step > 0 {
		bins++
	}
	report.Truncated = report.Truncated || bins > maxInferenceIntervals
	report.Intervals = slices.Clone(report.Intervals)
	if n := int(min(bins, maxInferenceIntervals)) - len(report.Intervals); n > 0 {
		report.Intervals = append(report.Intervals, make([]InferenceInterval, n)...)
	}
	return report
}

type modelHistogram struct {
	ModelWorkload
	hist map[int]uint64
}

// InferenceWindow measures one stage while keeping the run's shared cache.
// A run has only one measured stage active at a time.
type InferenceWindow struct {
	b              *Batcher
	startHits      uint64
	startCoalesced uint64
	startBypasses  uint64
	startLatency   [len(latencyBuckets)]uint64
	mu             sync.Mutex
	hist           map[int]uint64 // Physical batches by actual number of rows.
	models         map[batchKey]*modelHistogram
	timeline       *batchTimeline
}

func (b *Batcher) StartWindow() *InferenceWindow {
	return b.StartWindowWithTimeline(0)
}

func (b *Batcher) StartWindowWithTimeline(step time.Duration) *InferenceWindow {
	w := &InferenceWindow{b: b, startHits: b.hits.Load(), startCoalesced: b.coalesced.Load(),
		startBypasses: b.priorityBypasses.Load(), hist: make(map[int]uint64), models: make(map[batchKey]*modelHistogram)}
	for i := range w.startLatency {
		w.startLatency[i] = b.latency[i].Load()
	}
	if step >= time.Millisecond {
		w.timeline = &batchTimeline{start: time.Now(), step: step, BatchTimeline: BatchTimeline{IntervalMS: step.Milliseconds()}}
	}
	b.window.Store(w)
	return w
}

func (w *InferenceWindow) record(key batchKey, size int) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.timeline != nil {
		w.timeline.record(time.Now(), size)
	}
	w.hist[size]++
	m := w.models[key]
	if m == nil {
		m = &modelHistogram{ModelWorkload: ModelWorkload{ModelID: key.id, Head: key.head, ProfileID: key.profile},
			hist: make(map[int]uint64)}
		w.models[key] = m
	}
	m.Batches++
	m.Queries += uint64(size)
	m.PeakBatch = max(m.PeakBatch, size)
	m.hist[size]++
	if size >= LargeBatchRows {
		m.LargeRows += uint64(size)
	}
}

// End is called after the stage's predictions have returned. It takes a
// copy for the manifest, without modifying the Batcher's cache or totals.
func (w *InferenceWindow) End() Workload {
	w.b.window.CompareAndSwap(w, nil)
	w.mu.Lock()
	defer w.mu.Unlock()
	out := Workload{CacheHits: w.b.hits.Load() - w.startHits, Coalesced: w.b.coalesced.Load() - w.startCoalesced,
		PriorityBypasses: w.b.priorityBypasses.Load() - w.startBypasses}
	if w.timeline != nil {
		report := w.timeline.snapshot(time.Now())
		out.Timeline = &report
	}
	for _, m := range w.models {
		report := m.ModelWorkload
		report.MedianRowBatch = medianRowBatch(m.hist, m.Queries, m.PeakBatch)
		out.Models = append(out.Models, report)
		out.Batches += m.Batches
		out.Queries += m.Queries
		out.LargeRows += m.LargeRows
		out.PeakBatch = max(out.PeakBatch, m.PeakBatch)
	}
	slices.SortFunc(out.Models, func(a, b ModelWorkload) int {
		return cmp.Or(cmp.Compare(b.Queries, a.Queries), cmp.Compare(a.ModelID, b.ModelID),
			cmp.Compare(a.Head, b.Head), cmp.Compare(a.ProfileID, b.ProfileID))
	})
	out.MedianRowBatch = medianRowBatch(w.hist, out.Queries, out.PeakBatch)
	if out.Queries > 0 {
		q := (out.Queries*95 + 99) / 100
		var sum uint64
		for i, ms := range latencyBuckets {
			sum += w.b.latency[i].Load() - w.startLatency[i]
			if sum >= q {
				out.QueueP95MS = ms
				break
			}
		}
	}
	return out
}

func medianRowBatch(hist map[int]uint64, rows uint64, peak int) int {
	var n uint64
	mid := (rows + 1) / 2
	for size := 1; size <= peak; size++ {
		n += uint64(size) * hist[size]
		if n >= mid {
			return size
		}
	}
	return 0
}
