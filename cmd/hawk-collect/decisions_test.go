package main

import (
	"context"
	"math"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
	wta "github.com/pokerbot-lab/poker-core/value"

	"pokerlab/internal/cfr"
)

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
	row, err := d.price(context.Background(), decision{s, 13, 97, cfr.Distribution{0, 1}, table, [2]string{}})
	if err != nil || row.ESS != 8 {
		t.Fatal(row, err)
	}
	want := float64(s.Players[s.Actor].Stack+s.Pot()) / 1500
	if math.Abs(row.Q[5]-want) > 1e-9 || math.Abs(row.Q[2]-want) > 1e-9 {
		t.Fatal(row, want)
	}
}
