package cfr

import (
	"bytes"
	"context"
	"reflect"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
)

func TestCommonActionRNGMatchesManualFirstDecision(t *testing.T) {
	rules := poker.Rules{ID: "short-rollout-fixture", StartingStack: 20, LevelSeconds: 1,
		HandOverheadSeconds: 1, ActionSeconds: 1, Levels: [][2]int{{1, 2}, {10, 20}}}
	agent := func(_ context.Context, s poker.State, _ []byte) (Distribution, error) {
		if s.Hand == 1 {
			return Distribution{1: 1}, nil // Every raise/fold has zero mass.
		}
		_, legal := s.Grid()
		return Uniform(legal), nil
	}
	table := Table{agent, agent, agent}
	var compared int
	for seed := uint64(1); seed <= 24; seed++ {
		s := poker.New(rules, seed)
		seat := s.Actor
		if wideRegretTarget(poker.RNG(poker.Seed(seed, 22, uint64(seat)))) != 1 {
			continue
		}
		obs, err := Observation(s)
		if err != nil {
			t.Fatal(err)
		}
		grid, legal := s.Grid()
		var wins [poker.ActionCount]float32
		for i, a := range grid {
			if legal&(1<<i) == 0 {
				continue
			}
			next, err := s.Next(a)
			if err != nil {
				t.Fatal(err)
			}
			// Off the root, in-hand play is deterministic. Enumerating the
			// root actions and following check/call computes their action values
			// without the external-sampling walk or its regret reduction.
			for next.Hand == 1 && !next.Terminal() && next.Players[seat].Finish == 0 {
				next, err = next.Next(poker.Action{Kind: poker.CheckCall})
				if err != nil {
					t.Fatal(err)
				}
			}
			end, err := PlayUntil(t.Context(), next, table, poker.Seed(seed, 21), &Counters{},
				func(s poker.State) bool { return s.Players[seat].Finish != 0 })
			if err != nil {
				t.Fatal(err)
			}
			if end.Winner() == seat {
				wins[i] = 1
			}
		}
		want := make([]float32, poker.ActionCount)
		for i, v := range wins {
			if legal&(1<<i) != 0 {
				want[i] = v - wins[1]
			}
		}
		schedule := RegretSchedule{Wide: true, CommonRolloutRNG: true}
		for _, pool := range []*RolloutPool{nil, NewRolloutPool(4)} {
			var got []float32
			counts := &Counters{}
			result, err := RegretRootScheduled(t.Context(), rules, seed, seat, 1, table, nil, pool, schedule,
				counts, func(e Example) error {
					if bytes.Equal(e.Observation, obs) {
						got = e.Target
					}
					return nil
				})
			if err != nil || counts.Cuts.Load() == 0 || result.Value != float64(wins[1]) || !reflect.DeepEqual(got, want) {
				t.Fatalf("seed %d: root value %v, targets %v, want %v; err %v", seed, result.Value, got, want, err)
			}
		}
		compared++
	}
	if compared < 8 {
		t.Fatalf("only %d ordinary first hands were tested", compared)
	}
}
