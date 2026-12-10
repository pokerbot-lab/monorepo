package river

import (
	"context"
	"math"
	"testing"

	"pokerlab/internal/cfr"
	"pokerlab/internal/poker"
)

func TestRankSweepsMatchBruteForceWithBlockersAndTies(t *testing.T) {
	for _, board := range [][5]poker.Card{{0, 14, 29, 35, 44}, {8, 9, 10, 11, 12}} {
		h := handsOn(board)
		if len(h) != 1081 {
			t.Fatalf("wrong number of river combinations: %d", len(h))
		}
		opp := make([]float64, len(h))
		for i := range opp {
			opp[i] = float64((i*3)%17) / float64(len(opp)*8)
		}
		pay := [3]float64{-0.4, 0.04, 0.27}
		v := make([]float64, len(h))
		terminalValues(h, opp, v, pay)
		for i, hero := range h {
			var brute float64
			for j, other := range h {
				if !compatible(hero, other) {
					continue
				}
				event := poker.Tie
				if hero.rank > other.rank {
					event = poker.Win
				} else if hero.rank < other.rank {
					event = poker.Lose
				}
				brute += opp[j] * pay[event]
			}
			if math.Abs(brute-v[i]) > 1e-12 {
				t.Fatalf("wrong blocked payoff for %v: got %.9f want %.9f", hero, v[i], brute)
			}
		}
	}
}

func TestPublicCFRLearnsToyRiverBluffFrequency(t *testing.T) {
	// Hero has either the strongest or weakest hand, and villain has
	// the middle. The balanced strategy bets all strong hands and
	// bluffs a third of weak hands with the given bet size.
	h := []hand{
		{cards: [2]poker.Card{0, 1}, rank: 1},
		{cards: [2]poker.Card{2, 3}, rank: 2},
		{cards: [2]poker.Card{4, 5}, rank: 3},
	}
	leaf := func(p [3]float64) poker.RiverNode {
		return poker.RiverNode{Player: -1, Payoffs: [2][3]float64{p, {-p[2], -p[1], -p[0]}}}
	}
	tree := []poker.RiverNode{
		{Player: 0, Legal: 6, Child: [6]int{0, 1, 2}},
		leaf([3]float64{-1, 0, 1}),
		{Player: 1, Legal: 3, Child: [6]int{3, 4}},
		leaf([3]float64{1, 1, 1}),
		leaf([3]float64{-2, 0, 2}),
	}
	got, err := solve(context.Background(), tree, h, [2][]float64{{0.5, 0, 0.5}, {0, 1, 0}}, 5000)
	if err != nil || math.Abs(got[0][2]-1.0/3) > 0.04 || got[2][2] < 0.99 {
		t.Fatalf("solver missed toy equilibrium: %v %v", got, err)
	}
}

func TestResolverActsOnlyOnEligibleStatesAndFallsBackOnBudget(t *testing.T) {
	r, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	s, err := Fixture(r, 123, 0)
	if err != nil {
		t.Fatal(err)
	}
	resolver, _ := New(Config{Iterations: 6, MaxNodes: 1, MaxLikelihood: 16000, Workers: 4, Blend: 0.5})
	got, err := resolver.Agent(cfr.Random, nil)(ctx, s, nil)
	base, _ := cfr.Random(ctx, s, nil)
	if err != nil || got != base || resolver.Stats().NodeLimit != 1 {
		t.Fatalf("resolver failed to fall back on node budget: %v", err)
	}
	_, err = resolver.Agent(cfr.Random, nil)(ctx, poker.New(r, 123), nil)
	if err != nil || resolver.Stats().Eligible != 1 {
		t.Fatal("resolver entered an unsupported street/phase")
	}
	resolver, _ = New(Config{Iterations: 6, MaxNodes: 512, MaxLikelihood: 1, Workers: 4, Blend: 0.5})
	got, err = resolver.Agent(cfr.Random, nil)(ctx, s, nil)
	if err != nil || got != base || resolver.Stats().QueryLimit != 1 || resolver.Stats().LikelihoodRows != 0 {
		t.Fatalf("resolver did work above the likelihood budget: %v", err)
	}
	resolver, _ = New(Config{Iterations: 6, MaxNodes: 512, MaxLikelihood: 16000, Workers: 4, Blend: 0.5})
	got, err = resolver.Agent(cfr.Random, nil)(ctx, s, nil)
	if err != nil || resolver.Stats().Resolved != 1 {
		t.Fatalf("valid fixture did not resolve: %v %v", resolver.Stats(), err)
	}
	_, legal := s.Grid()
	sum := 0.0
	for i, p := range got {
		if p < 0 || legal&(1<<i) == 0 && p != 0 {
			t.Fatalf("illegal probability %v", got)
		}
		sum += p
	}
	if math.Abs(sum-1) > 1e-12 {
		t.Fatalf("strategy not normalized: %v", got)
	}
}

func TestRangeLikelihoodMultipliesBothSeatsPublicActions(t *testing.T) {
	r, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	s, err := Fixture(r, 123, 0)
	if err != nil {
		t.Fatal(err)
	}
	view, err := s.RiverPublic()
	if err != nil {
		t.Fatal(err)
	}
	h := handsOn(view.Board)
	a := evidence(view.Prefix, 0)
	blueprint := func(_ context.Context, s poker.State, _ []byte) (cfr.Distribution, error) {
		_, mask := s.Grid()
		p := cfr.Uniform(mask &^ (1 << 1))
		check := 0.2
		if s.OwnHole()[0].Rank() >= 6 {
			check = 0.8
		}
		for i := range p {
			p[i] *= 1 - check
		}
		p[1] = check
		return p, nil
	}
	p, err := likelihood(context.Background(), blueprint, nil, h, a, 4)
	if err != nil {
		t.Fatal(err)
	}
	var count [2]int
	for _, step := range a {
		count[step.Player]++
	}
	for i, w := range p {
		var weak, strong, sum float64
		for j, prob := range w {
			sum += prob
			if h[j].cards[0].Rank() < 6 {
				weak = prob
			} else {
				strong = prob
			}
		}
		if count[i] == 0 || math.Abs(sum-1) > 1e-12 || weak <= 0 ||
			math.Abs(strong/weak-math.Pow(4, float64(count[i]))) > 1e-9 {
			t.Fatalf("incorrect posterior for seat %d: ratio %.4f, sum %.8f", i, strong/weak, sum)
		}
	}
}
