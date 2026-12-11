package river

import (
	"context"
	"math"
	"testing"

	"pokerlab/internal/cfr"
	"pokerlab/internal/poker"
)

// Root values must be consistent with the solved policy: for every hand the
// value of the average policy cannot exceed the value of the best action, and
// the average gap must shrink with more CFR+ iterations.
func TestSolveValuesImproveWithIterations(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	state, err := Fixture(rules, 4242, 0)
	if err != nil {
		t.Fatal(err)
	}
	view, err := state.RiverPublic()
	if err != nil {
		t.Fatal(err)
	}
	tree, err := view.Tree(256)
	if err != nil {
		t.Fatal(err)
	}
	hands := handsOn(view.Board)
	n := len(hands)
	reach := [2][]float64{make([]float64, n), make([]float64, n)}
	for i := range reach[0] {
		reach[0][i] = 1 / float64(n)
		reach[1][i] = 1 / float64(n)
	}
	gap := func(policies []cfr.Distribution, values []float64) float64 {
		legal := tree[0].Legal
		var total float64
		for h := range hands {
			best, mix := math.Inf(-1), 0.0
			for a := 0; a < poker.ActionCount; a++ {
				if legal&(1<<a) == 0 {
					continue
				}
				q := values[a*n+h]
				mix += policies[h][a] * q
				if q > best {
					best = q
				}
			}
			if math.IsInf(best, -1) {
				continue
			}
			total += best - mix
		}
		return total / float64(n)
	}
	p20, v20, err := solveWithValues(context.Background(), tree, hands, reach, 20)
	if err != nil {
		t.Fatal(err)
	}
	p200, v200, err := solveWithValues(context.Background(), tree, hands, reach, 200)
	if err != nil {
		t.Fatal(err)
	}
	g20, g200 := gap(p20, v20), gap(p200, v200)
	t.Logf("mean best-action gap: 20 iters %.6f, 200 iters %.6f", g20, g200)
	if g20 < 0 || g200 < 0 {
		t.Fatalf("negative exploitability gap: %f %f", g20, g200)
	}
	if g200 > g20+1e-9 {
		t.Fatalf("gap did not improve: 20 iters %.6f, 200 iters %.6f", g20, g200)
	}
}

// The values must be deterministic for identical inputs, and the policy must
// place all of its mass on legal slots.
func TestSolveWithValuesIsDeterministicAndMasked(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	state, err := Fixture(rules, 99, 1)
	if err != nil {
		t.Fatal(err)
	}
	view, err := state.RiverPublic()
	if err != nil {
		t.Fatal(err)
	}
	tree, err := view.Tree(128)
	if err != nil {
		t.Skipf("fixture tree too large: %v", err)
	}
	hands := handsOn(view.Board)
	n := len(hands)
	reach := [2][]float64{make([]float64, n), make([]float64, n)}
	for i := range reach[0] {
		reach[0][i] = 1 / float64(n)
		reach[1][i] = 1 / float64(n)
	}
	p1, v1, err := solveWithValues(context.Background(), tree, hands, reach, 6)
	if err != nil {
		t.Fatal(err)
	}
	_, v2, err := solveWithValues(context.Background(), tree, hands, reach, 6)
	if err != nil {
		t.Fatal(err)
	}
	for i := range v1 {
		if v1[i] != v2[i] {
			t.Fatalf("values are not deterministic at %d", i)
		}
	}
	legal := tree[0].Legal
	for h := range hands {
		var sum float64
		for a := 0; a < poker.ActionCount; a++ {
			if legal&(1<<a) == 0 {
				if p1[h][a] != 0 {
					t.Fatalf("hand %d has mass on illegal slot %d", h, a)
				}
				if v1[a*n+h] != 0 {
					t.Fatalf("hand %d has a value on illegal slot %d", h, a)
				}
				continue
			}
			sum += p1[h][a]
			if math.IsNaN(v1[a*n+h]) || math.IsInf(v1[a*n+h], 0) {
				t.Fatalf("hand %d slot %d value is not finite", h, a)
			}
		}
		if math.Abs(sum-1) > 1e-9 {
			t.Fatalf("hand %d policy sums to %f", h, sum)
		}
	}
}
