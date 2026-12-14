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

func TestCoverageSupplementsAreBalancedOrderedAndUnmodified(t *testing.T) {
	dir := t.TempDir()
	var originals []cfr.Example
	for i := range 700 {
		g := make([]int32, 32)
		g[0], g[1], g[2] = int32(i%4), int32(2+i/4%2), int32(i)
		obs, err := proto.Marshal(&wire.Observation{Legal: 3, Globals: g})
		if err != nil {
			t.Fatal(err)
		}
		p := float32(i) / 700
		originals = append(originals, cfr.Example{Observation: obs, Target: []float32{p, 1 - p}, Iteration: 1})
	}
	src := []string{filepath.Join(dir, "fresh-0.parquet"), filepath.Join(dir, "fresh-1.parquet")}
	for i, rows := range [][]cfr.Example{originals[:350], originals[350:]} {
		if err := parquet.WriteFile(src[i], rows); err != nil {
			t.Fatal(err)
		}
	}
	out, err := stageCoverageSupplements(t.Context(), dir, src, 128, 88)
	if err != nil {
		t.Fatal(err)
	}
	again, err := stageCoverageSupplements(t.Context(), t.TempDir(), src, 128, 88)
	if err != nil || again.Control.Shard.SHA256 != out.Control.Shard.SHA256 ||
		again.Postflop.Shard.SHA256 != out.Postflop.Shard.SHA256 {
		t.Fatalf("sampling was not deterministic: %v", err)
	}
	for _, a := range []PolicyCoverageSupplement{out.Control, out.Postflop} {
		after, err := parquet.ReadFile[cfr.Example](a.Shard.LocalPath)
		if err != nil || len(after) != 128 {
			t.Fatalf("failed to read all supplement rows: %d %v", len(after), err)
		}
		var counts [policyStrataCount]uint64
		last := -1
		for _, x := range after {
			var o wire.Observation
			if err := proto.Unmarshal(x.Observation, &o); err != nil {
				t.Fatal(err)
			}
			id := int(o.Globals[2])
			if id <= last || id >= len(originals) || !reflect.DeepEqual(x, originals[id]) {
				t.Fatalf("row %d was changed, duplicated or out of source order after %d", id, last)
			}
			last = id
			group, err := policyStratum(int(o.Globals[1]), int(o.Globals[0]))
			if err != nil {
				t.Fatal(err)
			}
			counts[group]++
		}
		if counts != a.Rows || counts[0]+counts[1]+counts[2]+counts[3] != 64 ||
			counts[4]+counts[5]+counts[6]+counts[7] != 64 {
			t.Fatalf("geometry imbalance or wrong coverage receipt: %v", counts)
		}
	}
	g := out.Postflop.Rows
	if g != ([policyStrataCount]uint64{0, 60, 3, 1, 0, 60, 3, 1}) {
		t.Fatalf("wrong postflop quotas: %v", g)
	}
	if _, err := stageCoverageSupplements(t.Context(), t.TempDir(), src, 256, 88); err == nil {
		t.Fatal("did not fail on an infeasible flop quota")
	}
}
