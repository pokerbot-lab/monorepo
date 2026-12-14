package cfr

import (
	"math"
	"reflect"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
)

func TestTrajectoryPosteriorUsesObservedFocalActionAndKeepsRareSupport(t *testing.T) {
	rows := []Distribution{{.8, .2}, {.2, .8}}
	logs := []float64{math.Log(2), 0}
	q, ok := posteriorMixture(logs, rows)
	if !ok || math.Abs(q[0]-.6) > 1e-12 {
		t.Fatalf("incorrect prior target: %+v %t", q, ok)
	}
	observeTraceAction(logs, rows, 0)
	q, ok = posteriorMixture(logs, rows)
	if !ok || math.Abs(q[0]-11.0/15) > 1e-12 {
		t.Fatalf("incorrect posterior after first action: %+v %t", q, ok)
	}
	for range 2000 {
		observeTraceAction(logs, rows, 0)
	}
	q, ok = posteriorMixture(logs, rows)
	if !ok || math.Abs(q[0]-.8) > 1e-12 {
		t.Fatalf("underflow in long trajectory: %+v %t", q, ok)
	}
	observeTraceAction(logs, []Distribution{{0, 1}, {1, 0}}, 0)
	q, ok = posteriorMixture(logs, rows)
	if !ok || q != rows[1] {
		t.Fatalf("true rare support was discarded: %+v %t", q, ok)
	}
	observeTraceAction(logs, rows, 2)
	if _, ok := posteriorMixture(logs, rows); ok {
		t.Fatal("an impossible action history was given an invented teacher target")
	}
}

func TestTracesPreservePairedArenaPlay(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	teachers := []Snapshot{{Agent: Random, Weight: 1}, {Agent: Heuristic("pressure"), Weight: 3}}
	student := Heuristic("tight")
	lineup := Baselines()[1]
	const roots = 24
	offsets := make([][2]int, roots)
	got, err := VisitPairedTraces(t.Context(), rules, 42, roots, 4, teachers, student, student, lineup,
		func(block int, driver TraceDriver, decision TraceDecision) {
			offsets[block][driver]++
			if !decision.Supported || decision.Control != decision.Student {
				t.Errorf("invalid focal target: %+v", decision)
			}
		})
	if err != nil {
		t.Fatal(err)
	}
	want, err := EvaluateMixture(t.Context(), rules, 42, roots, 4, &Counters{}, teachers, student, lineup)
	if err != nil || got.BaseWinPct != want.WinPct || got.WinPct != want.BaseWinPct || got.DeltaPct != -want.DeltaPct {
		t.Fatalf("recording decisions changed gameplay: %+v %+v %v", got, want, err)
	}
	for _, byDriver := range offsets {
		if byDriver[0] == 0 || byDriver[1] == 0 {
			t.Fatalf("one driver produced no decisions: %v", byDriver)
		}
	}
}

func TestTrajectorySubstitutionIsNoOpForIdenticalPolicies(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, on := range []bool{false, true} {
		got, err := EvaluateTracePatch(t.Context(), rules, 17, 24, 8, []Snapshot{{Agent: Random, Weight: 1}},
			Random, Baselines()[2], func(poker.State) bool { return on })
		if err != nil || got.Score.DeltaPct != 0 || got.Score.IntervalPct == nil || *got.Score.IntervalPct != [2]float64{} ||
			(got.PatchedGames > 0) != on || (got.PatchedDecisions > 0) != on {
			t.Fatalf("substitution changed the paired game or mislabeled coverage: %+v %v", got, err)
		}
	}
}

func TestTrajectoryPatchPairsAllThreeArmsOnTheSameBlocks(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	lineup := Baselines()[0]
	student, control := Heuristic("pressure"), Heuristic("tight")
	const seed, roots, workers = 918, 64, 4
	got, err := evaluateTracePatch(t.Context(), rules, seed, roots, workers, []Snapshot{{Random, 1}}, student, control, lineup,
		func() tracePatchHooks {
			return tracePatchHooks{allow: func(poker.State) bool { return true }}
		})
	if err != nil || got.VsControl == nil || got.StudentVsControl == nil || got.PatchedGames != got.Score.GamesPerSide ||
		got.Score.DeltaPct == 0 {
		t.Fatalf("fixture did not exercise distinct policy arms: %+v %v", got, err)
	}
	a, err := Evaluate(t.Context(), rules, seed, roots, workers, &Counters{}, Random, control, lineup)
	if err != nil || !reflect.DeepEqual(a, *got.VsControl) {
		t.Fatalf("wrong patched-vs-control pairing: %+v vs %+v, %v", a, got.VsControl, err)
	}
	b, err := Evaluate(t.Context(), rules, seed, roots, workers, &Counters{}, student, control, lineup)
	if err != nil || !reflect.DeepEqual(b, *got.StudentVsControl) {
		t.Fatalf("wrong student-vs-control pairing: %+v vs %+v, %v", b, got.StudentVsControl, err)
	}
	if math.Abs(got.VsControl.DeltaPct-got.StudentVsControl.DeltaPct-got.Score.DeltaPct) > 1e-12 {
		t.Fatal("all three paired differences should use the same game outcomes")
	}
}
