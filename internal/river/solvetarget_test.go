package river

import (
	"context"
	"math"
	"testing"

	"pokerlab/internal/cfr"
	"pokerlab/internal/poker"
)

func uniformAgent(ctx context.Context, s poker.State, _ []byte) (cfr.Distribution, error) {
	_, mask := s.Grid()
	return cfr.Uniform(mask), nil
}

func TestSolveTargetProducesAProbabilityOverLegalSlots(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	state, err := Fixture(rules, 4242, 0)
	if err != nil {
		t.Fatal(err)
	}
	resolver, err := New(Config{Iterations: 64, MaxNodes: 256, MaxLikelihood: 16000, Workers: 4, Blend: 1})
	if err != nil {
		t.Fatal(err)
	}
	target, ok, err := resolver.SolveTarget(context.Background(), state, uniformAgent, nil, 0.05)
	if err != nil {
		t.Fatal(err)
	}
	if !ok {
		t.Skip("fixture is not a solvable river decision")
	}
	_, mask := state.Grid()
	var sum float64
	for a := 0; a < poker.ActionCount; a++ {
		if math.IsNaN(target[a]) || target[a] < 0 {
			t.Fatalf("invalid target %.6f at slot %d", target[a], a)
		}
		if mask&(1<<a) == 0 && target[a] != 0 {
			t.Fatalf("mass %.6f on illegal slot %d", target[a], a)
		}
		sum += target[a]
	}
	if math.Abs(sum-1) > 1e-9 {
		t.Fatalf("target sums to %f", sum)
	}
}

func TestSolveTargetRejectsNonRiverStates(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	resolver, err := New(Config{Iterations: 16, MaxNodes: 128, MaxLikelihood: 16000, Workers: 2, Blend: 1})
	if err != nil {
		t.Fatal(err)
	}
	state := poker.NewHeadsUp(rules, 7, 500, 0)
	if _, ok, err := resolver.SolveTarget(context.Background(), state, uniformAgent, nil, 0.05); err != nil || ok {
		t.Fatalf("preflop state accepted: ok=%v err=%v", ok, err)
	}
}
