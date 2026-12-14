package search

import (
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
	rollout "github.com/pokerbot-lab/poker-core/search"

	"pokerlab/internal/cfr"
)

func fixtureRules(t *testing.T) poker.Rules {
	t.Helper()
	r, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func testConfig() rollout.Config {
	return rollout.Config{Worlds: 16, Workers: 4, MaxLikelihood: 12000, MaxDecisions: 128, Blend: .5, Seed: 1723}
}

func TestAuditSeparatesPolicyArenaFromForecastLabels(t *testing.T) {
	rules := fixtureRules(t)
	cfg := testConfig()
	cfg.Tournament = true
	cfg.Worlds, cfg.MaxDecisions = 8, 512
	lineup := cfr.Lineup{Name: "fixture", HeadsUp: true, Opponent: [2]cfr.Agent{cfr.Random}}
	o := AuditConfig{Search: cfg, Street: 1, MaxHands: 1, Workers: 2, ForecastRoots: 16, ArenaBlocks: 8, Seed: 127}
	// The uniform frozen model makes the exercise fast and does not depend
	// on MinIO or CUDA. This remains a genuine tournament and label path.
	r, err := Audit(t.Context(), rules, lineup, cfr.Random, o)
	if err != nil || r.Play == nil || r.Play.GamesPerSide != 16 || r.Search == nil || r.Forecast == nil ||
		r.Forecast.Labeled == 0 || r.Forecast.RolloutBrier == nil || r.Forecast.LabeledMoves < 2*r.Forecast.Labeled ||
		r.Forecast.Candidates < r.Forecast.Labeled {
		t.Fatalf("missing independent arena or action-label results: %+v %v", r, err)
	}
}
