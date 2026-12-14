package cfr

import (
	"context"
	"math"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
)

type kuhn struct {
	cards [2]int
	trace string
}

var kuhnDeals = [][2]int{{0, 1}, {0, 2}, {1, 0}, {1, 2}, {2, 0}, {2, 1}}

func describeKuhn(_ context.Context, s kuhn) (Node[kuhn], error) {
	if s.cards[0] < 0 {
		return Node[kuhn]{Actor: -1, Legal: 63, Probability: Uniform(63),
			Child: func(i int) (kuhn, error) { return kuhn{cards: kuhnDeals[i]}, nil }}, nil
	}
	var v float64
	switch s.trace {
	case "bp":
		v = 1
	case "pbp":
		v = -1
	case "pp", "bb", "pbb":
		v = -1
		if s.cards[0] > s.cards[1] {
			v = 1
		}
		if s.trace != "pp" {
			v *= 2
		}
	}
	if v != 0 {
		return Node[kuhn]{Leaf: true, Value: v}, nil
	}
	actor := len(s.trace) % 2
	p := float64(s.cards[actor]+1) / 4
	return Node[kuhn]{Actor: actor, Legal: 3, Probability: Distribution{1 - p, p},
		Child: func(i int) (kuhn, error) {
			child := s
			child.trace += []string{"p", "b"}[i]
			return child, nil
		}}, nil
}

func TestExternalSamplingMatchesExactKuhn(t *testing.T) {
	type info struct {
		card  int
		trace string
	}
	base := kuhn{cards: [2]int{-1, -1}}
	ctx := context.Background()
	want := map[info]float64{}
	// Exact tree: propagate the reach of the non-traversing player and
	// chance only, and accumulate the advantage of betting.
	var exact func(kuhn, float64) float64
	exact = func(s kuhn, reach float64) float64 {
		n, _ := describeKuhn(ctx, s)
		if n.Leaf {
			return n.Value
		}
		var mean float64
		var values Distribution
		for i, p := range n.Probability {
			if p == 0 {
				continue
			}
			nextReach := reach
			if n.Actor != 0 {
				nextReach *= p
			}
			child, _ := n.Child(i)
			values[i] = exact(child, nextReach)
			mean += p * values[i]
		}
		if n.Actor == 0 {
			want[info{s.cards[0], s.trace}] += reach * (values[1] - mean)
		}
		return mean
	}
	ev := exact(base, 1)
	rng := poker.RNG(57)
	got := map[info]float64{}
	const n = 60000
	var total float64
	for range n {
		v, err := External(ctx, base, 0, rng, describeKuhn, func(s kuhn, r Targets) error {
			got[info{s.cards[0], s.trace}] += float64(r[1]) / n
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
		total += v / n
	}
	if math.Abs(total-ev) > 0.02 {
		t.Fatalf("sampled EV %v, exact EV %v", total, ev)
	}
	for k, w := range want {
		if math.Abs(got[k]-w) > 0.013 {
			t.Errorf("info %v: sampled %v, exact %v", k, got[k], w)
		}
	}
}

func TestExternalSamplingThreePlayers(t *testing.T) {
	type state struct{ depth, ones int }
	ctx := context.Background()
	describe := func(_ context.Context, s state) (Node[state], error) {
		if s.depth == 3 {
			v := 0.0
			if s.ones >= 2 {
				v = 1
			}
			return Node[state]{Leaf: true, Value: v}, nil
		}
		p := [...]float64{0.4, 0.25, 0.75}[s.depth]
		return Node[state]{Actor: s.depth, Legal: 3, Probability: Distribution{1 - p, p},
			Child: func(i int) (state, error) { return state{s.depth + 1, s.ones + i}, nil }}, nil
	}
	rng := poker.RNG(213)
	const n = 50000
	var ev, r1 float64
	for range n {
		v, err := External(ctx, state{}, 0, rng, describe, func(_ state, target Targets) error {
			r1 += float64(target[1]) / n
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
		ev += v / n
	}
	// Action 0 wins if both opponents choose 1; action 1 wins if either
	// chooses 1. The two opponents are sampled, not branched.
	v0, v1 := 0.25*0.75, 1-0.75*0.25
	want := 0.6*v0 + 0.4*v1
	if math.Abs(ev-want) > 0.01 || math.Abs(r1-(v1-want)) > 0.01 {
		t.Fatalf("sampled EV/regret %.4f/%.4f, expected %.4f/%.4f", ev, r1, want, v1-want)
	}
}
