package cfr

import (
	"context"
	"reflect"
	"testing"

	"pokerlab/internal/poker"
	"pokerlab/internal/wire"

	"google.golang.org/protobuf/proto"
)

type targetTickets struct {
	t     *testing.T
	draws [][2]int
}

func (r *targetTickets) IntN(n int) int {
	r.t.Helper()
	if len(r.draws) == 0 || r.draws[0][0] != n || r.draws[0][1] >= n {
		r.t.Fatalf("unexpected IntN(%d): %v", n, r.draws)
	}
	x := r.draws[0][1]
	r.draws = r.draws[1:]
	return x
}

func TestMatchedHandTargetBuckets(t *testing.T) {
	for _, tc := range []struct {
		draws [][2]int
		want  int
	}{
		{[][2]int{{100, 0}, {32007, 0}}, 1},
		{[][2]int{{100, 39}, {32007, 13674}}, 2},
		{[][2]int{{100, 39}, {32007, 32006}}, 6},
		{[][2]int{{100, 40}}, 7},
		{[][2]int{{100, 47}}, 7},
		{[][2]int{{100, 48}}, 8},
		{[][2]int{{100, 69}}, 8},
		{[][2]int{{100, 70}}, 9},
		{[][2]int{{100, 89}}, 9},
		{[][2]int{{100, 90}, {13700, 0}}, 10},
		{[][2]int{{100, 99}, {13700, 13699}}, 47},
	} {
		r := &targetTickets{t, tc.draws}
		if got := matchedHandTarget(r); got != tc.want || len(r.draws) != 0 {
			t.Fatalf("matched target %d, want %d", got, tc.want)
		}
	}
}

type boundaryFixture struct {
	t     *testing.T
	calls int
}

func (p *boundaryFixture) Predict(_ context.Context, _ *wire.Model, raw []byte) ([poker.ActionCount]float32, error) {
	var obs wire.Observation
	if err := proto.Unmarshal(raw, &obs); err != nil || obs.Globals[2] != 2 || obs.Legal != 0 || len(obs.History) != 0 ||
		!reflect.DeepEqual(obs.Cards, make([]uint32, 7)) {
		p.t.Fatalf("Value did not receive a public boundary: %v %v", &obs, err)
	}
	p.calls++
	return [poker.ActionCount]float32{}, nil
}

func TestMatchedLeafEvaluatorsPreserveFrozenTree(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	passive := func(_ context.Context, _ poker.State, _ []byte) (Distribution, error) {
		return Distribution{1: 1}, nil
	}
	table := Table{passive, passive, passive}
	rolloutTable := Table{Random, Random, Random}
	fork := func(ctx context.Context, n int, work Root, emit func(Example) error) error {
		for i := range n {
			if err := work(ctx, i, emit); err != nil {
				return err
			}
		}
		return nil
	}
	predictor := &boundaryFixture{t: t}
	value, err := BindBoundaryModel(predictor, &wire.Model{Head: "value", ProfileId: "fixture"}, "fixture")
	if err != nil {
		t.Fatal(err)
	}
	var want [][]byte
	var nodes, leaves uint64
	for i, leaf := range []HandLeaf{nil, SettledTournamentRollout(rolloutTable, &Counters{}), SettledBoundaryValue(value)} {
		seed := uint64(1)
		hero := poker.New(rules, seed).Actor
		var got [][]byte
		c := &Counters{}
		out, err := HandRegretRoot(t.Context(), rules, seed, hero, 1, 1, table, leaf, fork, c, func(e Example) error {
			got = append(got, e.Observation)
			return nil
		})
		if err != nil || !out.Reached || out.SettledHands < 2 || len(got) < 2 {
			t.Fatalf("arm %d: %v %v", i, out, err)
		}
		if i == 0 {
			want, nodes, leaves = got, c.Nodes.Load(), out.SettledHands
		} else if !reflect.DeepEqual(want, got) || nodes != c.Nodes.Load() || leaves != out.SettledHands {
			t.Fatalf("arm %d changed target hand tree or its row order", i)
		}
	}
	if predictor.calls == 0 || uint64(predictor.calls) >= leaves {
		t.Fatalf("did not exercise terminal bypass and public Value leaves: %d/%d", predictor.calls, leaves)
	}
}
