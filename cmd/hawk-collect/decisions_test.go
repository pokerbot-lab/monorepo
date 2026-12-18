package main

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
	wta "github.com/pokerbot-lab/poker-core/value"

	"pokerlab/internal/cfr"
)

func TestBR6BehaviorAndReplay(t *testing.T) {
	r, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	r.Grid10 = true
	s := poker.NewHeadsUp(r, 321, 750, 0)
	d := decisionCollector{br6: true, pool: &pool{fixedV2: true, current: &agent{bot: 2}, a2: &agent{bot: 2}}}
	ctx := t.Context()
	table, _ := d.lineup(s.Actor, poker.RNG(1))
	raw, play, err := d.behavior(ctx, s, s.Actor, table)
	want, _ := d.pool.current.distribution(ctx, s)
	continuation, _ := table[s.Actor](ctx, s, nil)
	if err != nil || raw != want || play != greedyMix(want, .7) || continuation != play {
		t.Fatal(raw, play, continuation, err)
	}
	table, _ = d.lineup(1-s.Actor, poker.RNG(2))
	opp, _ := table[s.Actor](ctx, s, nil)
	if opp != greedyMix(want, 1) {
		t.Fatal(opp)
	}
	p := cfr.Distribution{1: .2, 6: .4, 9: .4}
	m := greedyMix(p, .7)
	if math.Abs(m[6]-.82) > 1e-12 || math.Abs(m[9]-.12) > 1e-12 || greedyMix(p, 1)[6] != 1 {
		t.Fatal(m)
	}
}

func TestBR6RejectsHiddenHandsInconsistentWithGreedyHistory(t *testing.T) {
	r, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	r.Grid10 = true
	s := poker.NewHeadsUp(r, 321, 750, 0)
	opp := s.Actor
	hole := s.Hole(opp)
	s, err = s.Next(poker.Action{Kind: poker.CheckCall})
	if err != nil {
		t.Fatal(err)
	}
	view, err := s.SearchPublic()
	if err != nil {
		t.Fatal(err)
	}
	var table cfr.Table
	table[opp] = greedyAgent(func(_ context.Context, state poker.State, _ []byte) (cfr.Distribution, error) {
		if state.Hole(opp) == hole {
			return cfr.Distribution{.4, .6}, nil
		}
		return cfr.Distribution{.6, .4}, nil
	}, 1)
	actual := trueRivals(s, view)
	if lw, err := prefixLogLikelihood(t.Context(), view, table, s.Actor, actual); err != nil || lw != 0 {
		t.Fatal(lw, err)
	}
	other := sampleRivals(view, poker.RNG(17))
	if lw, err := prefixLogLikelihood(t.Context(), view, table, s.Actor, other); err != nil || !math.IsInf(lw, -1) {
		t.Fatal(lw, err)
	}
}

func TestAverageWorldsKeepsProfitableCall(t *testing.T) {
	row := decisionRow{P: cfr.Distribution{.5, .5}}
	err := averageWorlds(&row, 3, []float64{math.Log(.3), math.Log(.7)}, []cfr.Distribution{{.4, .7}, {.4, .3}})
	if err != nil || math.Abs(row.Q[1]-row.Q[0]-.02) > 1e-12 || math.Abs(row.ESS-1/.58) > 1e-10 || math.Abs(row.AdvVar[1]-.0084) > 1e-10 {
		t.Fatal(row, err)
	}
}

func TestRootBudget(t *testing.T) {
	q := quotas(80000)
	for i, v := range []int{25600, 19200, 17600, 17600} {
		if q[i]+q[i+4] != v || q[i+4] != v*44/100 {
			t.Fatal(q)
		}
	}
}

func TestRootPricesUseObservedHandAndOpponent(t *testing.T) {
	r, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	s := poker.NewHeadsUp(r, 321, 750, 0)
	for s.Hand < 2 || s.Street != 3 {
		s, err = s.Next(poker.Action{Kind: poker.CheckCall})
		if err != nil {
			t.Fatal(err)
		}
	}
	view, err := s.SearchPublic()
	if err != nil {
		t.Fatal(err)
	}
	world, err := view.World(trueRivals(s, view), 47)
	other := 1 - s.Actor
	if err != nil || world.Hole(other) != s.Hole(other) {
		t.Fatal("wrong hidden deal", err)
	}
	// Against a player who always folds to a bet, every nonzero bet wins
	// the same pot independently of the sampled private hand.
	policy := func(_ context.Context, s poker.State, _ []byte) (cfr.Distribution, error) {
		if s.Actor == other && s.ToCall() > 0 && s.Street == 3 {
			return cfr.Distribution{1}, nil
		}
		return cfr.Distribution{0, 1}, nil
	}
	hero := func(_ context.Context, s poker.State, _ []byte) (cfr.Distribution, error) {
		return cfr.Distribution{0, 1}, nil
	}
	table := cfr.Table{policy, policy, policy}
	table[s.Actor] = hero
	d := decisionCollector{net: &wta.Net{}, particles: 8, runouts: 24, depth: 6}
	rows := make([]decisionRow, 1)
	err = d.priceBatch(context.Background(), []decision{{s, 13, 97, cfr.Distribution{0, 1}, table, [2]string{}}}, rows)
	row := rows[0]
	if err != nil || row.ESS != 8 {
		t.Fatal(row, err)
	}
	want := float64(s.Players[s.Actor].Stack+s.Pot()) / 1500
	if math.Abs(row.Q[5]-want) > 1e-9 || math.Abs(row.Q[2]-want) > 1e-9 {
		t.Fatal(row, want)
	}
}

func TestWorldScheduleAndResume(t *testing.T) {
	r, err := poker.LoadRules("../../config/spin3x4-live.json")
	if err != nil {
		t.Fatal(err)
	}
	r.Grid10 = true
	policy := func(_ context.Context, s poker.State, _ []byte) (cfr.Distribution, error) {
		_, m := s.Grid()
		return cfr.Uniform(m), nil
	}
	var roots []decision
	for i := 0; i < 4; i++ {
		s := poker.NewHeadsUp(r, uint64(i+42), 750, 0)
		for s.Street < i {
			s, err = s.NextInHand(poker.Action{Kind: poker.CheckCall})
			if err != nil {
				t.Fatal(err)
			}
		}
		p, _ := policy(t.Context(), s, nil)
		roots = append(roots, decision{s, uint64(i), uint64(91 + i), p, cfr.Table{policy, policy, policy}, [2]string{"self", ""}})
	}
	d := decisionCollector{net: &wta.Net{}, workers: 1, particles: 8, runouts: 4, depth: 4}
	want, got := make([]decisionRow, len(roots)), make([]decisionRow, len(roots))
	for i := range roots {
		if err := d.priceBatch(t.Context(), roots[i:i+1], want[i:i+1]); err != nil {
			t.Fatal(err)
		}
	}
	dir := t.TempDir()
	b, err := json.Marshal(want[1])
	if err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(filepath.Join(dir, "decisions-000000.jsonl"), b, 0600); err != nil {
		t.Fatal(err)
	}
	cache, err := readCheckpoints(dir, d.particles)
	if err != nil {
		t.Fatal(err)
	}
	got[1] = cache[rowKey{want[1].Tour, string(want[1].Obs), want[1].Rivals}]
	roots[1].table = cfr.Table{} // verified rows must not be recomputed
	d.workers = 16
	if err := d.priceBatch(t.Context(), roots, got); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatal("scheduling or checkpoint changed labels")
	}
}
