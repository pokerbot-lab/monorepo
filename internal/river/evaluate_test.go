package river

import (
	"context"
	"math"
	"testing"

	"pokerlab/internal/cfr"
	"pokerlab/internal/poker"
)

// alwaysCall never raises, so every root action leads to a pure showdown. That
// makes the on-policy value computable in closed form and pins the walk down.
func alwaysCall(ctx context.Context, s poker.State, _ []byte) (cfr.Distribution, error) {
	var d cfr.Distribution
	d[1] = 1
	return d, nil
}

func TestEvaluateMatchesCheckDownShowdown(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	state, err := Fixture(rules, 4242, 0)
	if err != nil {
		t.Fatal(err)
	}
	resolver, err := New(Config{Iterations: 32, MaxNodes: 256, MaxLikelihood: 16000,
		Workers: 4, Blend: 1, Hands: 32, EvalDepth: 6})
	if err != nil {
		t.Fatal(err)
	}
	values, ok, err := resolver.Evaluate(context.Background(), state, alwaysCall, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !ok {
		t.Skip("fixture is not a solvable river decision")
	}
	hands, hero, reach, _, ok, err := resolver.riverRoot(context.Background(), state, alwaysCall, nil)
	if err != nil || !ok {
		t.Fatalf("river root: ok=%v err=%v", ok, err)
	}
	view, err := state.RiverPublic()
	if err != nil {
		t.Fatal(err)
	}
	grid, mask := state.Grid()
	for a := 0; a < poker.ActionCount; a++ {
		if mask&(1<<a) == 0 {
			if values[a] != 0 {
				t.Fatalf("value %.6f on illegal slot %d", values[a], a)
			}
			continue
		}
		next, err := state.NextPublic(grid[a])
		if err != nil {
			t.Fatal(err)
		}
		for !next.Terminal() {
			g, _ := next.Grid()
			if next, err = next.NextPublic(g[1]); err != nil {
				t.Fatal(err)
			}
		}
		want := make([]float64, len(hands))
		terminalValues(hands, reach[1], want, view.Payoffs(next)[0])
		if math.Abs(values[a]-want[hero]) > 1e-9 {
			t.Fatalf("slot %d: walk %.9f, showdown %.9f", a, values[a], want[hero])
		}
	}
}

func TestEvaluateIsDeterministicAndFinite(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	state, err := Fixture(rules, 777, 1)
	if err != nil {
		t.Fatal(err)
	}
	resolver, err := New(Config{Iterations: 16, MaxNodes: 256, MaxLikelihood: 16000,
		Workers: 2, Blend: 1, Hands: 24})
	if err != nil {
		t.Fatal(err)
	}
	a, ok, err := resolver.Evaluate(context.Background(), state, uniformAgent, nil)
	if err != nil || !ok {
		t.Fatalf("first: ok=%v err=%v", ok, err)
	}
	b, _, err := resolver.Evaluate(context.Background(), state, uniformAgent, nil)
	if err != nil {
		t.Fatal(err)
	}
	for i := range a {
		if math.IsNaN(a[i]) || math.IsInf(a[i], 0) {
			t.Fatalf("non-finite value at slot %d", i)
		}
		if a[i] != b[i] {
			t.Fatalf("not deterministic at slot %d: %v vs %v", i, a[i], b[i])
		}
	}
}

func TestSolveValuesReturnsUtilityNotProbability(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	state, err := Fixture(rules, 4242, 0)
	if err != nil {
		t.Fatal(err)
	}
	resolver, err := New(Config{Iterations: 32, MaxNodes: 256, MaxLikelihood: 16000,
		Workers: 4, Blend: 1, Hands: 32})
	if err != nil {
		t.Fatal(err)
	}
	values, ok, err := resolver.SolveValues(context.Background(), state, uniformAgent, nil)
	if err != nil || !ok {
		t.Skip("fixture is not a solvable river decision")
	}
	for a, v := range values {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatalf("non-finite value %.6f at slot %d", v, a)
		}
		// Centered stack share: strictly inside the pot-size bound, never a
		// log-probability.
		if v < -1.5 || v > 1.5 {
			t.Fatalf("value %.6f at slot %d is outside stack-share units", v, a)
		}
	}
}

func TestRiverRootKeepsSubsampleSortedByRank(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	state, err := Fixture(rules, 4242, 0)
	if err != nil {
		t.Fatal(err)
	}
	resolver, err := New(Config{Iterations: 8, MaxNodes: 256, MaxLikelihood: 16000,
		Workers: 2, Blend: 1, Hands: 32})
	if err != nil {
		t.Fatal(err)
	}
	hands, hero, _, _, ok, err := resolver.riverRoot(context.Background(), state, uniformAgent, nil)
	if err != nil || !ok {
		t.Skip("fixture is not a solvable river decision")
	}
	if len(hands) != 32 {
		t.Fatalf("hands=%d, want the 32-hand cap", len(hands))
	}
	for i := 1; i < len(hands); i++ {
		if hands[i].rank < hands[i-1].rank {
			t.Fatalf("hand order broken at %d: terminalValues rank sweep is invalid", i)
		}
	}
	own := state.OwnHole()
	if own[0] > own[1] {
		own[0], own[1] = own[1], own[0]
	}
	if hands[hero].cards != own {
		t.Fatalf("hero index %d does not hold the acting hand", hero)
	}
}

type batchOf struct{ agent cfr.Agent }

func (f batchOf) InferBatch(ctx context.Context, states []poker.State) ([]cfr.Distribution, error) {
	out := make([]cfr.Distribution, len(states))
	for i, s := range states {
		d, err := f.agent(ctx, s, nil)
		if err != nil {
			return nil, err
		}
		out[i] = d
	}
	return out, nil
}

func TestEvaluateBatchMatchesSequential(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	state, err := Fixture(rules, 4242, 0)
	if err != nil {
		t.Fatal(err)
	}
	resolver, err := New(Config{Iterations: 16, MaxNodes: 256, MaxLikelihood: 16000,
		Workers: 2, Blend: 1, Hands: 32})
	if err != nil {
		t.Fatal(err)
	}
	seq, ok, err := resolver.Evaluate(context.Background(), state, uniformAgent, nil)
	if err != nil || !ok {
		t.Skip("fixture is not a solvable river decision")
	}
	batched, ok, err := resolver.Evaluate(context.Background(), state, uniformAgent, batchOf{uniformAgent})
	if err != nil || !ok {
		t.Fatalf("batch: ok=%v err=%v", ok, err)
	}
	for a := range seq {
		if math.Abs(seq[a]-batched[a]) > 1e-12 {
			t.Fatalf("slot %d: sequential %.12f, batched %.12f", a, seq[a], batched[a])
		}
	}
}
