package traverse

import (
	"bytes"
	"context"
	"reflect"
	"strings"
	"testing"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/wire"

	"google.golang.org/protobuf/proto"
)

func TestSoloTeacherRelabelsButDoesNotDriveStrategy(t *testing.T) {
	j := job(t)
	j.Roots = nil
	for i := range 26 {
		j.Roots = append(j.Roots, &wire.TraverseRoot{Seed: uint64(85 + i), Seat: int32(i % 3), ModelIds: []string{"", "", ""}})
	}
	run := func(j *wire.TraverseJob, p neural.Predictor) ([]cfr.Example, *wire.TraverseCounts) {
		var rows []cfr.Example
		stats, err := ExecuteParallel(t.Context(), j, p, 3, 0, func(e cfr.Example) error {
			rows = append(rows, e)
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
		return rows, stats
	}
	baseline, oldCounts := run(j, nil)
	solo := proto.CloneOf(j)
	solo.StrategyLabelModelId = "singleton"
	solo.Models = []*wire.Model{{Id: "singleton", Head: "advantage"}}
	got, counts := run(solo, neural.PredictFunc(func(_ context.Context, m *wire.Model, obs []byte) (neural.Vector, error) {
		if m.Id != "singleton" || len(obs) == 0 {
			t.Error("label prediction escaped the approved observation")
		}
		return neural.Vector{-1, 2, -1, -1, -1, -1}, nil
	}))
	if len(got) == 0 || len(got) != len(baseline) || !proto.Equal(counts, oldCounts) {
		t.Fatalf("a label changed the traversal: %d vs %d rows", len(got), len(baseline))
	}
	want := cfr.Targets{1: 1}
	for i, row := range got {
		if !bytes.Equal(row.Observation, baseline[i].Observation) || row.Iteration != baseline[i].Iteration ||
			!reflect.DeepEqual(row.Target, want[:]) {
			t.Fatalf("bad solo label or observation order at row %d", i)
		}
	}
	solo.Models[0].Head = "policy"
	if _, err := Execute(t.Context(), solo, nil, func(cfr.Example) error { return nil }); err == nil || !strings.Contains(err.Error(), "approved Advantage") {
		t.Fatalf("unexpected invalid label model result: %v", err)
	}
}
