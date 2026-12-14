package cfr

import (
	"context"
	"reflect"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
)

// Deliberately cancel within a seed. Treating line results on the same block
// as independent would incorrectly produce a nonzero interval.
func TestCombinedArenaScoreRespectsSharedBlocks(t *testing.T) {
	pairs := []PairedArena{
		{lineup: Lineup{Name: "a"}, seed: 8, blocks: []pairedWins{{2, 0}, {0, 2}}},
		{lineup: Lineup{Name: "b"}, seed: 8, blocks: []pairedWins{{0, 2}, {2, 0}}},
	}
	s, err := CombinedArenaScore("3-max", pairs)
	if err != nil || s.GamesPerSide != 12 || s.DeltaPct != 0 || s.IntervalPct == nil || *s.IntervalPct != [2]float64{} {
		t.Fatalf("unexpected combined estimate %+v: %v", s, err)
	}
	pairs[1].seed++
	if _, err := CombinedArenaScore("incompatible", pairs); err == nil {
		t.Fatal("different deal seeds cannot be combined block-by-block")
	}
}

func TestPairedArenaIdenticalPoliciesHaveZeroGap(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, lineup := range Baselines() {
		var counts Counters
		p := Heuristic("pressure")
		s, err := Evaluate(context.Background(), rules, 42, 8, 4, &counts, p, p, lineup)
		if err != nil {
			t.Fatal(err)
		}
		if s.WinPct != s.BaseWinPct || s.DeltaPct != 0 || s.IntervalPct == nil ||
			*s.IntervalPct != [2]float64{} || counts.Games.Load() != uint64(s.GamesPerSide*2) {
			t.Fatalf("unpaired results: %+v", s)
		}
	}
}

func TestArenaSnapshotChoiceIsSeededAndIndependentOfWorkerCount(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	lineup := Baselines()[0]
	p := Heuristic("pressure")
	a, err := EvaluateMixture(t.Context(), rules, 42, 32, 4, &Counters{}, []Snapshot{{p, 3}}, p, lineup)
	if err != nil || a.DeltaPct != 0 {
		t.Fatalf("one-snapshot arena changed the paired policy: %+v %v", a, err)
	}
	mix := []Snapshot{{p, 3}, {Random, 2}}
	b, err := EvaluateMixture(t.Context(), rules, 42, 32, 1, &Counters{}, mix, p, lineup)
	if err != nil {
		t.Fatal(err)
	}
	c, err := EvaluateMixture(t.Context(), rules, 42, 32, 8, &Counters{}, mix, p, lineup)
	if err != nil || !reflect.DeepEqual(b, c) {
		t.Fatalf("snapshot draw changed with scheduling: %+v %+v %v", b, c, err)
	}
	reverse, err := EvaluatePolicyAgainstTeachers(t.Context(), rules, 42, 32, 4, &Counters{}, p, mix, lineup)
	r := reverse.Score()
	if err != nil || r.WinPct != b.BaseWinPct || r.BaseWinPct != b.WinPct ||
		*r.IntervalPct != [2]float64{-b.IntervalPct[1], -b.IntervalPct[0]} {
		t.Fatalf("teacher-control arena played a different mixture: %+v / %+v / %v", r, b, err)
	}
	if _, err := EvaluateMixture(t.Context(), rules, 42, 32, 1, &Counters{}, []Snapshot{{p, 0}}, p, lineup); err == nil {
		t.Fatal("accepted a zero-weight mixture")
	}
}

func TestMixturePairUsesBothSeededMixturesOnSameTournaments(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	a := []Snapshot{{Heuristic("pressure"), 2}, {Random, 3}}
	b := []Snapshot{{Heuristic("tight"), 2}, {Random, 3}}
	lineup := Baselines()[1]
	const seed, blocks = 92, 32
	pair := func(a, b []Snapshot) Score {
		t.Helper()
		s, err := EvaluateMixturePair(t.Context(), rules, seed, blocks, 4, &Counters{}, a, b, lineup)
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	same, pairAB, pairBA := pair(a, a), pair(a, b), pair(b, a)
	if same.WinPct != same.BaseWinPct || *same.IntervalPct != [2]float64{} ||
		pairAB.DeltaPct == 0 || pairAB.WinPct != pairBA.BaseWinPct || pairAB.BaseWinPct != pairBA.WinPct ||
		*pairAB.IntervalPct != [2]float64{-pairBA.IntervalPct[1], -pairBA.IntervalPct[0]} {
		t.Fatalf("incorrect mixture pairing: %+v %+v %+v", same, pairAB, pairBA)
	}
	legacy, err := EvaluateMixture(t.Context(), rules, seed, blocks, 1, &Counters{}, a, Heuristic("tight"), lineup)
	if err != nil || !reflect.DeepEqual(legacy, pair(a, []Snapshot{{Heuristic("tight"), 1}})) {
		t.Fatalf("pair does not preserve the existing single-control result: %+v %v", legacy, err)
	}
	if _, err := EvaluateMixturePair(t.Context(), rules, seed, blocks, 4, &Counters{}, a, nil, lineup); err == nil {
		t.Fatal("accepted an empty control")
	}
}
