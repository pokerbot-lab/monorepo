package lab

import (
	"bytes"
	"testing"

	"pokerlab/internal/cfr"
	"pokerlab/internal/poker"

	"google.golang.org/protobuf/proto"
)

func TestDecisionFixtureReferences(t *testing.T) {
	r, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	r.ExactBlindClock = true
	fixtures, err := decisionFixtures(r)
	if err != nil {
		t.Fatal(err)
	}
	if len(fixtures) != 14 {
		t.Fatalf("got %d fixtures", len(fixtures))
	}
	for i, f := range fixtures {
		t.Run(f.id, func(t *testing.T) {
			ref, err := decisionReference(t.Context(), f, 2048, poker.Seed(965018374232166521, uint64(i)), 0)
			if err != nil || ref.Best != f.expected {
				t.Fatalf("expected %d: %+v, %v", f.expected, ref, err)
			}
			v, err := f.state.SearchPublic()
			if err != nil {
				t.Fatal(err)
			}
			h := f.holes
			if len(f.values) > 1 {
				h[1] = f.values[len(f.values)-1]
			}
			world, err := v.World(h, 134)
			if err != nil || !proto.Equal(world.Observation(), v.Decision().Observation()) ||
				!proto.Equal(f.state.Observation(), v.Decision().Observation()) {
				t.Fatal("hidden world or reconstruction changed the input")
			}
			if f.hard && f.state.Active() == 2 {
				wantCall := float64(100 * f.expected)
				if ref.Actions[1].Name != "call" || ref.Actions[1].WinPct != wantCall {
					t.Fatalf("expected exact call payoff %g, got %+v", wantCall, ref.Actions)
				}
			}
			if f.id == "side-pot-win-side" {
				grid, mask := world.Grid()
				if mask != 3 {
					t.Fatalf("raises should be masked, got %06b", mask)
				}
				settled, err := world.NextInHand(grid[1])
				if err != nil || !settled.Terminal() || settled.Players[0].Stack != 1200 ||
					settled.Players[1].Stack != 300 || settled.Players[2].Finish == 0 {
					t.Fatalf("wrong side-pot awards: %+v, %v", settled.Players, err)
				}
			}
		})
	}

	f := fixtures[0]
	h := f.holes
	h[1] = f.values[len(f.values)-1]
	other, err := poker.NewDecisionAuditHand(r, f.stacks, f.start.Hand, f.start.Button, f.start.Clock, h, f.board)
	if err != nil {
		t.Fatal(err)
	}
	a, err := cfr.PublicBoundary(f.start)
	if err != nil {
		t.Fatal(err)
	}
	b, err := cfr.PublicBoundary(other)
	if err != nil || !bytes.Equal(a.Observation, b.Observation) {
		t.Fatal("Value input changed with the hidden deal")
	}
}

func TestDecisionPredictionDiscountsUncertainErrors(t *testing.T) {
	f := DecisionCase{ID: "test", Expected: 0, MinMass: 0.95, Actions: []DecisionAction{
		{Slot: 0}, {Slot: 1, GapPP: 3}, {Slot: 2, GapPP: 20, Bad: true},
	}}
	out := decisionPrediction(f, cfr.Distribution{0.5, 0.25, 0.25}, cfr.Distribution{0.5, 0.5})
	if out.PolicyLossPP != 5.75 || out.PolicyBadMass != 0.25 || out.AdvantageBadMass != 0 ||
		out.AdvantageTop != -1 || *out.PolicyPass {
		t.Fatalf("bad audit score: %+v", out)
	}
	if err := checkAuditProbabilities([]float64{0.5, 0.4, 0.1}, 3); err == nil {
		t.Fatal("illegal mass accepted")
	}
}
