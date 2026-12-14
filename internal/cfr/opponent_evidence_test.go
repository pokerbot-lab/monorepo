package cfr

import (
	"reflect"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
)

func TestOpponentEvidenceNeedsInformativeActionsFromTheRemainingSeat(t *testing.T) {
	a := ObservedAction{Seat: 1, Street: 0, Players: 3, Legal: 7, Slot: 2}
	key := evidenceContext(a)
	profiles := &OpponentProfiles{counts: [...]map[actionContext]actionFrequency{
		{key: {rows: 100, slots: [poker.ActionCount]uint64{100, 0, 0}}},
		{key: {rows: 100, slots: [poker.ActionCount]uint64{0, 0, 100}}},
		{key: {rows: 100, slots: [poker.ActionCount]uint64{0, 0, 100}}},
	}}
	gate := &opponentEvidence{profiles: profiles}
	for range 100 {
		gate.observe(ObservedAction{Seat: a.Seat, Street: 0, Players: 3, Legal: 4, Slot: 2})
		gate.observe(ObservedAction{Seat: a.Seat, Street: 1, Players: 3, Legal: 7, Slot: 2})
	}
	for range evidenceMinActions - 1 {
		gate.observe(a)
	}
	if gate.accepts(a.Seat) || gate.bySeat[a.Seat].actions != evidenceMinActions-1 {
		t.Fatal("forced or unseen contexts reached the evidence threshold")
	}
	gate.observe(a)
	if !gate.accepts(a.Seat) || gate.accepts(0) || gate.accepts(2) {
		t.Fatal("evidence leaked from one opponent to another")
	}
	a.Slot = 0
	for range 20 {
		gate.observe(a)
	}
	if gate.accepts(a.Seat) {
		t.Fatal("the gate stayed open despite contradictory observed actions")
	}
	a.Slot = 2
	hu := a
	hu.Players = 2
	for _, p := range profiles.counts {
		p[evidenceContext(hu)] = p[key]
	}
	transition := &opponentEvidence{profiles: profiles, minBeforeHU: 3}
	for range 20 {
		transition.observe(hu)
	}
	if transition.accepts(a.Seat) {
		t.Fatal("prior HU play was mistaken for pre-transition evidence")
	}
	for range 3 {
		transition.observe(a)
	}
	if !transition.accepts(a.Seat) {
		t.Fatal("sufficient transition evidence did not open the gate")
	}
}

func TestObservedPatchDoesNotShareEvidenceBetweenWorkers(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	fit, err := FitOpponentProfiles(t.Context(), rules, 18, 256)
	if err != nil {
		t.Fatal(err)
	}
	mix := []Snapshot{{Agent: Random, Weight: 1}, {Agent: Heuristic("pressure"), Weight: 3}}
	student := Heuristic("tight")
	const roots = 96
	serial, err := EvaluateObservedHUPatch(t.Context(), rules, 19, roots, 1, mix, student, Baselines()[1], fit, 0)
	if err != nil || serial.PatchedGames == 0 {
		t.Fatalf("expected informative states on the seeded held-out deal blocks: %+v %v", serial, err)
	}
	parallel, err := EvaluateObservedHUPatch(t.Context(), rules, 19, roots, 8, mix, student, Baselines()[1], fit, 0)
	if err != nil || !reflect.DeepEqual(serial, parallel) {
		t.Fatalf("evidence should be private to each tournament: %+v %+v %v", serial, parallel, err)
	}
}

func TestTransitionGateNeverPatchesAnArenaThatStartsHeadsUp(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	fit, err := FitOpponentProfiles(t.Context(), rules, 18, 128)
	if err != nil {
		t.Fatal(err)
	}
	l := Lineup{Name: "pressure HU", HeadsUp: true, Opponent: [2]Agent{Heuristic("pressure")}}
	got, err := EvaluateObservedHUPatch(t.Context(), rules, 20, 64, 4, []Snapshot{{Agent: Random, Weight: 1}},
		Heuristic("tight"), l, fit, 3)
	if err != nil || got.PatchedGames != 0 || got.Score.DeltaPct != 0 {
		t.Fatalf("HU play must not count as evidence from 3-max: %+v %v", got, err)
	}
}

func TestObservedPatchWithoutEvidenceKeepsThePairedStudent(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	got, err := EvaluateObservedHUPatch(t.Context(), rules, 123, 24, 4, []Snapshot{
		{Agent: Heuristic("tight"), Weight: 3}, {Agent: Random, Weight: 1},
	}, Heuristic("pressure"), Baselines()[1], &OpponentProfiles{}, 0)
	if err != nil || got.PatchedGames != 0 || got.PatchedDecisions != 0 ||
		got.Score.DeltaPct != 0 || got.Score.IntervalPct == nil || *got.Score.IntervalPct != [2]float64{} {
		t.Fatalf("an uninformative observer changed play: %+v %v", got, err)
	}
}

func TestOpponentCalibrationCountsOnlyLegalFocalActions(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	fit, err := FitOpponentProfiles(t.Context(), rules, 17, 24)
	if err != nil {
		t.Fatal(err)
	}
	for i, perContext := range fit.counts {
		var total uint64
		for key, sample := range perContext {
			if key.players != 2 && key.players != 3 {
				t.Fatalf("unexpected public table size: %+v", key)
			}
			var n uint64
			for slot, count := range sample.slots {
				if key.legal&(1<<slot) == 0 && count != 0 {
					t.Fatalf("model counted an illegal action: %+v", key)
				}
				n += count
			}
			if n != sample.rows {
				t.Fatal("inconsistent observed context totals")
			}
			total += n
		}
		if total == 0 || total != fit.rows[i] {
			t.Fatal("calibration did not cover the style")
		}
	}
}
