package river

import (
	"context"
	"errors"
	"math"
	"testing"
	"time"

	"pokerlab/internal/cfr"
	"pokerlab/internal/poker"
)

func facingRiverBet(t *testing.T) poker.State {
	t.Helper()
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	s, err := Fixture(rules, 1234, 0)
	if err != nil {
		t.Fatal(err)
	}
	grid, legal := s.Grid()
	if legal&(1<<5) == 0 {
		t.Fatal("fixture cannot shove")
	}
	s, err = s.Next(grid[5])
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func TestClosingForecastConservesProbabilityAndKeepsReplaysSeeded(t *testing.T) {
	s := facingRiverBet(t)
	cfg := ForecastConfig{Replays: 4, Workers: 1, MaxLikelihood: 16000, MaxDecisions: 256, Seed: 42}
	p, reason, err := ForecastClosing(t.Context(), s, cfr.Random, cfg)
	if err != nil || reason != "" || p.SimulatedGames == 0 || p.LikelihoodRows == 0 {
		t.Fatalf("missing forecast: %+v %q %v", p, reason, err)
	}
	if math.Abs(p.Showdown[0]+p.Showdown[1]+p.Showdown[2]-1) > 1e-12 {
		t.Fatalf("bad conditional showdown distribution: %v", p.Showdown)
	}
	for _, v := range []float64{p.Fold.ChipShare, p.Fold.Rollout, p.Call.ChipShare, p.Call.Rollout, p.UniformCall} {
		if math.IsNaN(v) || v < 0 || v > 1 {
			t.Fatalf("invalid tournament probability: %v", v)
		}
	}
	cfg.Workers = 12
	q, reason, err := ForecastClosing(t.Context(), s, cfr.Random, cfg)
	if err != nil || reason != "" || p != q {
		t.Fatalf("changing scheduling changed search: %+v %+v %q %v", p, q, reason, err)
	}
}

func TestShowdownIgnoresOverlappingOpponentCards(t *testing.T) {
	hands := []hand{{[2]poker.Card{1, 2}, 6}, {[2]poker.Card{1, 3}, 7},
		{[2]poker.Card{3, 4}, 4}, {[2]poker.Card{5, 6}, 6}, {[2]poker.Card{7, 8}, 8}}
	got, ok := showdown(hands, 0, []float64{100, 100, 2, 1, 1})
	if !ok || got != [3]float64{.25, .25, .50} {
		t.Fatalf("blockers or showdown outcomes are wrong: %v", got)
	}
}

func TestClosingForecastHonorsBudgetsAndParentCancellation(t *testing.T) {
	s := facingRiverBet(t)
	cfg := ForecastConfig{Replays: 4, Workers: 8, MaxLikelihood: 1, MaxDecisions: 256}
	unused := func(context.Context, poker.State, []byte) (cfr.Distribution, error) {
		return cfr.Distribution{}, errors.New("predictions must not start beyond likelihood budget")
	}
	if _, reason, err := ForecastClosing(t.Context(), s, unused, cfg); reason != "likelihood_budget" || err != nil {
		t.Fatalf("expected row budget fallback: %q %v", reason, err)
	}
	cfg.MaxLikelihood, cfg.DecisionTimeout = 16000, 5*time.Millisecond
	blocked := func(ctx context.Context, _ poker.State, _ []byte) (cfr.Distribution, error) {
		<-ctx.Done()
		return cfr.Distribution{}, ctx.Err()
	}
	if _, reason, err := ForecastClosing(t.Context(), s, blocked, cfg); reason != "decision_deadline" || err != nil {
		t.Fatalf("expected per-decision fallback: %q %v", reason, err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, _, err := ForecastClosing(ctx, s, unused, cfg); !errors.Is(err, context.Canceled) {
		t.Fatalf("parent cancellation was swallowed: %v", err)
	}
}

func TestForecastBrierUsesBinaryLabelsNotSquaredDeviationFromTheirMean(t *testing.T) {
	if got := brier(.5, .5); got != .25 {
		t.Fatalf("incorrect Brier against a balanced set of binary labels: %v", got)
	}
}
