package neural

import (
	"context"
	"testing"
	"time"

	"pokerlab/internal/wire"
)

func TestWindowMeasuresBatchesSeparatelyFromSharedCache(t *testing.T) {
	b := NewBatcher(t.Context(), Config{BatchSize: 1, QueueSize: 1, MaxWait: time.Millisecond, CacheBytes: 1024},
		func(context.Context, *wire.Model, [][]byte) ([]Vector, error) { return []Vector{{1}}, nil })
	defer b.Close()
	m := &wire.Model{Id: "frozen", Head: "policy"}
	predict := func(obs string) {
		t.Helper()
		if _, err := b.Predict(t.Context(), m, []byte(obs)); err != nil {
			t.Fatal(err)
		}
	}
	w := b.StartWindowWithTimeline(5 * time.Second)
	predict("same")
	predict("same")
	got := w.End()
	if got.Batches != 1 || got.Queries != 1 || got.CacheHits != 1 || got.MedianRowBatch != 1 ||
		len(got.Models) != 1 || got.Models[0].ModelID != m.Id {
		t.Fatalf("bad initial window: %+v", got)
	}
	if got.Timeline == nil || len(got.Timeline.Intervals) == 0 || got.Timeline.Intervals[0].Queries != 1 {
		t.Fatalf("timeline did not count the physical batch: %+v", got.Timeline)
	}
	predict("outside the window")
	w = b.StartWindow()
	predict("same")
	got = w.End()
	if got.Batches != 0 || got.Queries != 0 || got.CacheHits != 1 || got.MedianRowBatch != 0 || len(got.Models) != 0 ||
		got.Timeline != nil {
		t.Fatalf("window leaked previous inference: %+v", got)
	}
}

func TestWindowMedianIsWeightedByRowsAndSeparatesCheckpoints(t *testing.T) {
	b := NewBatcher(t.Context(), Config{}, nil)
	defer b.Close()
	w := b.StartWindow()
	for range 64 {
		w.record(batchKey{id: "sparse", head: "policy"}, 2)
	}
	w.record(batchKey{id: "dense", head: "advantage"}, 2048)
	got := w.End()
	if got.Queries != 2176 || got.Batches != 65 || got.PeakBatch != 2048 || got.MedianRowBatch != 2048 ||
		got.LargeRows != 2048 || len(got.Models) != 2 || got.Models[0].ModelID != "dense" ||
		got.Models[0].MedianRowBatch != 2048 || got.Models[1].Queries != 128 || got.Models[1].MedianRowBatch != 2 {
		t.Fatalf("invalid batch distribution: %+v", got)
	}
}

func TestInferenceTimelineCountsPhysicalRowsAndRetainsGaps(t *testing.T) {
	start := time.Now()
	step := 5 * time.Second
	trace := &batchTimeline{start: start, step: step}
	trace.record(start, 7)
	trace.record(start.Add(step-time.Nanosecond), 1024)
	trace.record(start.Add(2*step), 2048)
	trace.record(start.Add(maxInferenceIntervals*step), 1024)
	want := []InferenceInterval{
		{Batches: 2, Queries: 1031, LargeRows: 1024, PeakBatch: 1024}, {},
		{Batches: 1, Queries: 2048, LargeRows: 2048, PeakBatch: 2048},
	}
	if !trace.Truncated || len(trace.Intervals) != len(want) {
		t.Fatalf("incorrect range of timing bins: %+v", trace)
	}
	for i := range want {
		if trace.Intervals[i] != want[i] {
			t.Fatalf("bin %d: got %+v, want %+v", i, trace.Intervals[i], want[i])
		}
	}
	report := trace.snapshot(start.Add(4 * step))
	if report.DurationMS != 20000 || len(report.Intervals) != 4 ||
		report.Intervals[3] != (InferenceInterval{}) || len(trace.Intervals) != 3 {
		t.Fatalf("missing trailing idle bin or snapshot mutated the timeline: %+v", report)
	}
	if tail := trace.snapshot(start.Add((maxInferenceIntervals + 3) * step)); !tail.Truncated ||
		len(tail.Intervals) != maxInferenceIntervals {
		t.Fatalf("timeline exceeded its retention limit: %d intervals, truncated %t", len(tail.Intervals), tail.Truncated)
	}
}
