package lab

import (
	"context"
	"testing"
	"time"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/wire"
)

func TestBatchProfileFreezesTraceAndCapsMemory(t *testing.T) {
	m := &wire.Model{Id: "checkpoint", Head: "policy"}
	obs := []byte{1, 2, 3}
	var trace inferenceTrace
	for range maxTraceRows + 1 {
		trace.record(m, obs)
	}
	obs[0] = 5
	if !trace.truncated || len(trace.rows) != maxTraceRows || trace.rows[0].obs[0] != 1 {
		t.Fatal("trace did not retain a bounded immutable prefix")
	}
	var tiny inferenceTrace
	tiny.record(m, make([]byte, maxTraceBytes+1))
	tiny.record(m, obs)
	if len(tiny.rows) > 0 || !tiny.truncated {
		t.Fatal("oversized trace skipped a request instead of truncating its prefix")
	}
	var a, b BatchProfile
	prepareReplay([]inferenceTrace{trace}, &a)
	trace.rows[0].obs[0]++
	prepareReplay([]inferenceTrace{trace}, &b)
	if a.Requests != maxTraceRows || a.Models != 1 || a.Truncated != 1 || a.TraceSHA256 == b.TraceSHA256 {
		t.Fatalf("incorrect replay fingerprint or metadata: %+v %+v", a, b)
	}
}

func TestBatchProfileSendsEveryRequestToThePinnedModel(t *testing.T) {
	var trace [2]inferenceTrace
	models := [2]*wire.Model{{Id: "a", Head: "policy"}, {Id: "b", Head: "advantage"}}
	for i := range trace {
		for k := range 6 {
			trace[i].record(models[(i+k)%2], []byte{byte(k % 2)})
		}
	}
	replay := prepareReplay(trace[:], &BatchProfile{})
	infer := func(extra float32) neural.InferenceFunc {
		return func(_ context.Context, model *wire.Model, observations [][]byte) ([]neural.Vector, error) {
			out := make([]neural.Vector, len(observations))
			for i, obs := range observations {
				out[i][0] = float32(obs[0]) + extra
				out[i][1] = float32(model.Id[0])
			}
			return out, nil
		}
	}
	cfg := neural.Config{BatchSize: 2, QueueSize: 2, MaxWait: 100 * time.Microsecond}
	var counts cfr.Counters
	_, baseline, err := replay.measure(t.Context(), cfg, 1, infer(0), &counts, nil)
	if err != nil || len(baseline) != 12 {
		t.Fatalf("baseline: %v", err)
	}
	for _, offset := range replay.offsets {
		if offset < 0 || offset >= len(baseline) {
			t.Fatal("invalid offset")
		}
	}
	for i, rows := range replay.traces {
		for j, r := range rows {
			if v := baseline[replay.offsets[i]+j]; v[0] != float32(r.obs[0]) || v[1] != float32(r.model.Id[0]) {
				t.Fatal("wrong model or observation in replay")
			}
		}
	}
	profile, _, err := replay.measure(t.Context(), cfg, 2, infer(0.25), &counts, baseline)
	if err != nil || profile.MaxAbsLogitDelta != 0.25 || profile.Inference.Queries != 12 || profile.Inference.Hits != 0 ||
		counts.Roots.Load() != 24 {
		t.Fatalf("incorrect replay stats: %+v, %v", profile, err)
	}
	if got := batchCases(16, 2, time.Millisecond); len(got) != 2 || got[0].Workers != 2 {
		t.Fatalf("did not deduplicate equivalent configs: %+v", got)
	}
}
