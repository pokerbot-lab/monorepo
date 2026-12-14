package lab

import (
	"context"
	"math"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/parquet-go/parquet-go"
	coreobs "github.com/pokerbot-lab/poker-core/observation"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/wire"
)

func TestTransferReplayChangesOnlyTargets(t *testing.T) {
	dir := t.TempDir()
	var rows []cfr.Example
	for i := range 1027 {
		g := make([]int32, 32)
		g[0], g[1], g[2] = int32(i%4), 3, int32(i)
		obs, err := proto.Marshal(&coreobs.Observation{Globals: g, Legal: 7})
		if err != nil {
			t.Fatal(err)
		}
		rows = append(rows, cfr.Example{Observation: obs, Iteration: 1, Target: []float32{.5, .5, 0, 0, 0, 0}})
	}
	source := filepath.Join(dir, "source.parquet")
	if err := parquet.WriteFile(source, rows); err != nil {
		t.Fatal(err)
	}
	teacher := &wire.Model{Id: "test-advantage", Head: "advantage"}
	var batches []int
	fake := func(_ context.Context, m *wire.Model, obs [][]byte) ([]neural.Vector, error) {
		if m != teacher {
			t.Fatal("wrong teacher")
		}
		batches = append(batches, len(obs))
		v := make([]neural.Vector, len(obs))
		for i := range v {
			v[i] = neural.Vector{-1, 2, 6, 1000}
		}
		return v, nil
	}
	paths, receipts, stats, err := relabelTransferReplay(t.Context(), dir, []string{source}, teacher, fake)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(batches, []int{1024, 3}) || len(receipts) != 1 ||
		stats.Rows != int64(len(rows)) || stats.Changed != int64(len(rows)) || stats.Variation != .75 {
		t.Fatalf("unexpected relabel receipt: %v %+v", batches, stats)
	}
	a, n, err := transferObservationDigest(t.Context(), []string{source})
	if err != nil {
		t.Fatal(err)
	}
	b, m, err := transferObservationDigest(t.Context(), paths)
	if err != nil || a != b || n != m || n != 1027 {
		t.Fatalf("observations, order or counts changed: %v", err)
	}
	after, err := parquet.ReadFile[cfr.Example](paths[0])
	if err != nil {
		t.Fatal(err)
	}
	for i, x := range after {
		want := rows[i]
		want.Target = []float32{0, .25, .75, 0, 0, 0}
		if !reflect.DeepEqual(x, want) {
			t.Fatalf("incorrect replay at row %d: %+v", i, x)
		}
	}
}

func TestTransferTargetFallsBackToUniformLegal(t *testing.T) {
	x := cfr.Example{Iteration: 1, Target: []float32{.75, .25, 0, 0, 0, 0}}
	v := neural.Vector{-3, -2, 500}
	y, tv, err := transferTarget(3, x, v)
	if err != nil || y != (cfr.Targets{.5, .5}) || tv != .25 {
		t.Fatalf("wrong legal fallback: %v %.2f %v", y, tv, err)
	}
	v[0] = float32(math.NaN())
	if _, _, err := transferTarget(3, x, v); err == nil {
		t.Fatal("nonfinite Advantage output accepted")
	}
}
