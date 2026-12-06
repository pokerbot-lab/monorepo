package vr

import (
	"context"
	"reflect"
	"testing"

	"pokerlab/internal/poker"
	"pokerlab/internal/wire"
)

func TestExactTerminalReplaysProductionDealsWithoutChangingTrajectory(t *testing.T) {
	rules := testRules(t)
	for _, c := range []struct {
		id      int
		b       poker.HandBoundary
		hero    int
		actions []int
		exact   int
	}{
		{150207, poker.HandBoundary{Hand: 12, Clock: 219, Button: 0, Stacks: [3]int{1021, 479, 0}}, 1, []int{1, 1, 1, 1, 2, 4, 1, 2, 5, 0}, 1},
		{75869, poker.HandBoundary{Hand: 3, Clock: 50, Button: 0, Stacks: [3]int{470, 0, 1030}}, 0, []int{1, 1, 1, 1, 2, 1, 4, 0}, 0},
	} {
		start := Start{Boundary: c.b, Traverser: c.hero}
		seed := poker.Seed(20261201, 9013, 124, uint64(c.id))
		play := func(enabled bool, last int) Episode {
			// A fixed policy on earlier nodes, and σ(fold)=1 on the river.
			n := 0
			pi := func(_ context.Context, obs *wire.Observation) (Distribution, error) {
				a := c.actions[n]
				n++
				if n == len(c.actions) {
					a = last
				}
				if obs.Legal&(1<<a) == 0 {
					t.Fatalf("invalid replay at %d/%d", c.id, n)
				}
				var p Distribution
				p[a] = 1
				return p, nil
			}
			ep, err := sampleEpisode(t.Context(), rules, start, seed, 124, 128, 1e-12, pi, nil, nil, nil, 5, enabled, false)
			if err != nil || n != len(c.actions) {
				t.Fatalf("I124/%d: %v", c.id, err)
			}
			return ep
		}
		for last := 0; last <= 1; last++ {
			raw, ex := play(false, last), play(true, last)
			if ex.ExactTerminal != c.exact || raw.Payoff != ex.Payoff || !reflect.DeepEqual(raw.Critic, ex.Critic) || !reflect.DeepEqual(raw.Strategy, ex.Strategy) {
				t.Fatal("terminal estimator changed trajectory")
			}
			n := len(raw.Advantage) - c.exact
			if !reflect.DeepEqual(raw.Advantage[:n], ex.Advantage[:n]) {
				t.Fatal("terminal label leaked into upstream backup")
			}
			if c.exact > 0 {
				y := ex.Advantage[n].Target
				if !closeTo(y[1]-y[0], 689./1500) || y[last] != 0 {
					t.Fatalf("bad exact target: %v", y)
				}
			}
		}
	}
}

func TestPreflopLabelOnlyAtTraverserBB(t *testing.T) {
	rules := testRules(t)
	for hero := 0; hero < 2; hero++ {
		start := Start{Boundary: poker.HandBoundary{Hand: 15, Clock: 230, Button: 0, Stacks: [3]int{980, 520, 0}}, Traverser: hero}
		pi := func(_ context.Context, o *wire.Observation) (p Distribution, err error) {
			if len(o.History) == 0 {
				p[5] = 1
			} else {
				p[0], p[1] = .7, .3
			}
			return
		}
		play := func(on bool) Episode {
			out, err := sampleEpisode(t.Context(), rules, start, 77, 5, 128, 1e-12, pi, nil, nil, nil, 5, true, on)
			if err != nil {
				t.Fatal(err)
			}
			return out
		}
		a, b := play(false), play(true)
		if hero == 0 {
			if !reflect.DeepEqual(a, b) {
				t.Fatal("changed the SB traverser's upstream value")
			}
			continue
		}
		if b.ExactOpenShove != 1 || b.ExactTerminal != 0 || len(b.Advantage) != 1 || len(b.Critic) != 2 {
			t.Fatal("wrong number of labels or played actions")
		}
		state, _ := start.Boundary.Redeal(rules, hero, poker.Seed(77, 1))
		g, _ := state.Grid()
		state, _ = state.NextInHand(g[5])
		d, _ := state.OpenShoveDelta()
		y := b.Advantage[0].Target
		if !closeTo(y[0], -.3*d/1500) || !closeTo(y[1], .7*d/1500) {
			t.Fatalf("wrong centered advantage %v", y)
		}
		b.ExactOpenShove = 0
		b.Advantage = a.Advantage
		if !reflect.DeepEqual(a, b) {
			t.Fatal("changed the played trajectory")
		}
	}
}
