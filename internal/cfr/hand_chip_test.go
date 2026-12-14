package cfr

import (
	"bytes"
	"context"
	"math"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
	wire "github.com/pokerbot-lab/poker-core/observation"
	"google.golang.org/protobuf/proto"
)

func TestHandChipRegretAgainstSettledBranchValues(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	passive := func(_ context.Context, _ poker.State, _ []byte) (Distribution, error) { return Distribution{1: 1}, nil }
	table := Table{passive, passive, passive}
	var probes, rows, offPolicy int
	for seed := uint64(1); seed <= 32; seed++ {
		s := poker.New(rules, seed)
		seat := s.Actor
		startStack := s.Players[seat].Stack + s.Players[seat].Paid
		if wideRegretTarget(poker.RNG(poker.Seed(seed, 22, uint64(seat)))) != 1 {
			continue
		}
		grid, mask := s.Grid()
		var stacks [poker.ActionCount]int
		for a, move := range grid {
			if mask&(1<<a) == 0 {
				continue
			}
			n, err := s.NextInHand(move)
			for err == nil && !n.Terminal() {
				n, err = n.NextInHand(poker.Action{Kind: poker.CheckCall})
			}
			if err != nil {
				t.Fatal(err)
			}
			stacks[a] = n.Players[seat].Stack
		}
		raw, err := Observation(s)
		if err != nil {
			t.Fatal(err)
		}
		var found bool
		counters := &Counters{}
		result, err := HandChipRegretRoot(t.Context(), rules, seed, seat, 3, table, OrdinaryRegret,
			func(ctx context.Context, n int, work Root, emit func(Example) error) error {
				for i := range n {
					if err := work(ctx, i, emit); err != nil {
						return err
					}
				}
				return nil
			}, counters, func(e Example) error {
				rows++
				var obs wire.Observation
				if proto.Unmarshal(e.Observation, &obs) != nil || obs.Globals[2] != 1 || e.Iteration != 3 {
					t.Fatal("label escaped the target hand")
				}
				if bytes.Equal(e.Observation, raw) {
					found = true
					for a, x := range e.Target {
						var want float64
						if mask&(1<<a) != 0 {
							want = float64(stacks[a]-stacks[1]) / 1500
						}
						if math.Abs(float64(x)-want) > 1e-7 {
							t.Fatalf("slot %d: got %f, want %f", a, x, want)
						}
						if a != 1 && want != 0 {
							offPolicy++
						}
					}
				}
				return nil
			})
		if err != nil || !found || !result.Reached || result.SettledHands <= 1 || counters.Cuts.Load() != 0 ||
			math.Abs(result.Value-float64(stacks[1]-startStack)/1500) > 1e-12 {
			t.Fatalf("incorrect hand root %+v, exact stack %d: %v", result, stacks[1], err)
		}
		probes++
	}
	if probes == 0 || rows <= probes || offPolicy == 0 {
		t.Fatal("did not compare multiple hero decisions and zero-probability actions")
	}
	t.Logf("compared %d exact first decisions, checked %d same-hand rows", probes, rows)
}
