package vrrun

import (
	"slices"
	"testing"

	"pokerlab/internal/vrwire"
)

func TestBoundedCriticFitSize(t *testing.T) {
	for _, tc := range []struct {
		rows, sampled int64
		limit, steps  int
	}{
		{0, 0, 1268, 0},
		{1, 1, 1268, 1},
		{34_000, 34_000, 1000, 17},
		{1_000_000, 1_000_000, 1268, 489},
		{3_000_000, 3_000_000, 1560, 1465},
		{10_000_000, 10_000_000, 5000, 4883},
		{3_000_000, 2_048_000, 1000, 1000},
	} {
		steps, sampled := onePassSize(tc.rows, 2048, tc.limit)
		if steps != tc.steps || sampled != tc.sampled {
			t.Errorf("%d rows up to %d steps: got %d/%d want %d/%d", tc.rows, tc.limit, steps, sampled, tc.steps, tc.sampled)
		}
	}
}

func TestFreshEpochProductionBudget(t *testing.T) {
	p := freshEpochParent(17)
	if p.Version != 14 || p.Recipe.Episodes != 80_000 || p.Recipe.ProtectedStarts != 4_000 || p.Recipe.Epsilon != .2 ||
		p.AdvantageEpochs != (AdvantageEpochs{R: 8, Instant: 3}) || p.validateAdvantageEpochs() != nil {
		t.Fatalf("wrong parent: %+v", p)
	}
	for _, tc := range []struct {
		role      string
		rows      int64
		wantSteps int
	}{
		{"R", 0, 0},
		{"R", 122_764, 480},
		{"r", 122_764, 180},
		{"R", 323_584, 1264},
		{"R", 323_585, -1}, // Finishing all eight epochs would be 1272 steps.
	} {
		n := p.AdvantageEpochs.forRole(tc.role)
		steps, sampled, err := adaptiveFitSize(tc.rows, p.AdvBatch, budget(p.Recipe, tc.role).Steps, n)
		if tc.wantSteps < 0 {
			if err == nil {
				t.Fatal("strict epoch limit silently truncated an epoch")
			}
		} else if err != nil || steps != tc.wantSteps || sampled != tc.rows*int64(n) {
			t.Errorf("%s %d rows: %d steps, %d sampled, err=%v", tc.role, tc.rows, steps, sampled, err)
		}
	}
	a := []string{"a", "b", "c", "d", "e", "f", "g", "h"}
	g := Generation{Config: p, Fits: map[string]*vrwire.Result{
		"R": {AdvantageEpochSha256: a}, "r": {AdvantageEpochSha256: slices.Clone(a[:3])},
	}}
	if err := checkSharedAdvantageEpochs(&g); err != nil {
		t.Fatal(err)
	}
	g.Fits["r"].AdvantageEpochSha256[2] = "d"
	if err := checkSharedAdvantageEpochs(&g); err == nil {
		t.Fatal("accepted a different shared epoch")
	}
}
