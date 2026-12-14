package lab

import (
	"context"
	"log"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"
	"github.com/pokerbot-lab/poker-core/solver"

	"pokerlab/internal/cfr"
	"pokerlab/internal/river"
)

type RiverReport struct {
	Score    cfr.Score    `json:"score"`
	Search   solver.Stats `json:"search"`
	Seconds  float64      `json:"seconds"`
	Protocol string       `json:"protocol"`
}

type RiverAuditReport struct {
	river.AuditReport
	Seconds  float64 `json:"seconds"`
	Opponent string  `json:"opponent"`
}

func (o Options) riverConfig() solver.Config {
	return solver.Config{Iterations: o.RiverIterations, MaxNodes: o.RiverNodes, MaxLikelihood: o.RiverLikelihood,
		Blend: o.RiverBlend, Workers: min(o.Workers, 32)}
}

func (r *run) riverArena(ctx context.Context, it int, policy cfr.Agent) (*RiverReport, error) {
	resolver, err := solver.New(r.options.riverConfig())
	if err != nil {
		return nil, err
	}
	a := resolver.ScriptedAgent(policy, func(s poker.State) bool { return s.Hand == 1 && !s.ActorHasActed() })
	lineup := cfr.Lineup{Name: "scripted river / first decision vs tight", HeadsUp: true,
		Opponent: [2]cfr.Agent{cfr.Heuristic("tight")}, Start: solver.Fixture}
	var counts cfr.Counters
	r.monitor.Stage(it, "river-arena", lineup.Name, "seed blocks", r.options.RiverSeeds, &counts)
	t0 := time.Now()
	// One active resolve at a time; likelihood queries within it can batch.
	score, err := cfr.Evaluate(ctx, r.rules, poker.Seed(r.options.Seed, 720), r.options.RiverSeeds, 1,
		&counts, a, policy, lineup)
	if err != nil {
		return nil, err
	}
	stats := resolver.Stats()
	log.Printf("river A/B: %.1f%% vs %.1f%% (%+0.1f pp; %d games/side), resolved %d/%d at %.1f ms",
		score.WinPct, score.BaseWinPct, score.DeltaPct, score.GamesPerSide, stats.Resolved, stats.Eligible, stats.MeanMillis)
	return &RiverReport{Score: score, Search: stats, Seconds: time.Since(t0).Seconds(),
		Protocol: "scripted-pre-river-is-not-evidence:v2"}, nil
}

func (o Options) riverAuditConfig() river.AuditConfig {
	return river.AuditConfig{Roots: o.RiverAuditRoots, Replays: o.RiverAuditReplays,
		Workers: min(o.Workers, 16), MaxLikelihood: o.RiverLikelihood, Seed: poker.Seed(o.Seed, 721)}
}

func (r *run) riverAudit(ctx context.Context, it int, policy cfr.Agent) (*RiverAuditReport, error) {
	cfg := r.options.riverAuditConfig()
	var counts cfr.Counters
	r.monitor.Stage(it, "river-audit", "Organic HU ranges and independent continuations", "seed blocks", cfg.Roots, &counts)
	t0 := time.Now()
	report, err := river.Audit(ctx, r.rules, cfg, policy, cfr.Heuristic("tight"), &counts)
	if err != nil {
		return nil, err
	}
	secs := time.Since(t0).Seconds()
	log.Printf("river audit: %d/%d reached river, %d exact endings, %d range budget skips in %.2fs",
		report.Reached, report.Roots, report.ExactEnds, report.RangeBudgetSkip, secs)
	if p := report.Range; p != nil {
		log.Printf("range NLL (%d): blueprint %.4f, known opponent %.4f, uniform %.4f",
			p.Scored, p.BlueprintNLL, p.KnownOpponentNLL, p.UniformNLL)
	}
	if p := report.Leaf; p != nil {
		log.Printf("leaf (%d x %d): chip share %.4f, rollout win %.4f, RMSE %.4f, noise-adjusted MSE %.5f",
			p.Boundaries, p.ReplaysPerBoundary, p.MeanChipShare, p.MeanRolloutWin, p.ObservedRMSE, p.NoiseAdjustedMSE)
	}
	return &RiverAuditReport{AuditReport: report, Seconds: secs, Opponent: "tight"}, nil
}
