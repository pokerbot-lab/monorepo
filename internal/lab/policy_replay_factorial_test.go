package lab

import (
	"path/filepath"
	"reflect"
	"testing"

	"github.com/parquet-go/parquet-go"
	wire "github.com/pokerbot-lab/poker-core/observation"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/cfr"
)

func TestWeightedReplayOnlyChangesLossWeights(t *testing.T) {
	dir := t.TempDir()
	var rows []cfr.Example
	for i := range 65 {
		g := make([]int32, 32)
		g[0], g[1], g[2] = 0, 2, int32(i+1)
		if i == 64 {
			g[0], g[1] = 3, 3 // cap an exceptionally rare stratum
		}
		obs, err := proto.Marshal(&wire.Observation{Legal: 3, Globals: g})
		if err != nil {
			t.Fatal(err)
		}
		rows = append(rows, cfr.Example{Observation: obs, Target: []float32{.25, .75}, Iteration: 1})
	}
	p := filepath.Join(dir, "original.parquet")
	if err := parquet.WriteFile(p, rows); err != nil {
		t.Fatal(err)
	}
	dst, receipts, strat, err := stageWeightedPolicyReplay(t.Context(), dir, []string{p})
	if err != nil || len(receipts) != 1 || len(strat) != 2 || strat[0].Weight != 16 || strat[1].Weight != 64 {
		t.Fatalf("unexpected reweighting: %+v %v", strat, err)
	}
	after, err := parquet.ReadFile[cfr.Example](dst[0])
	if err != nil || len(after) != len(rows) {
		t.Fatalf("failed to read all staged examples: %d %v", len(after), err)
	}
	for i, x := range after {
		want := rows[i]
		want.Iteration = 16
		if i == 64 {
			want.Iteration = 64
		}
		if !reflect.DeepEqual(want, x) {
			t.Fatalf("changed a row other than its loss weight at %d: %+v", i, x)
		}
	}
}
