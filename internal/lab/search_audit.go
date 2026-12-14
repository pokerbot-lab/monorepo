package lab

import (
	"context"
	"fmt"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"
	rollout "github.com/pokerbot-lab/poker-core/search"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/search"
	"pokerlab/internal/wire"
)

type SearchAuditOptions struct {
	Manifest        string        `json:"manifest"`
	Generation      int           `json:"generation"`
	Python          string        `json:"python"`
	Device          string        `json:"device"`
	Lineup          string        `json:"lineup"`
	Street          string        `json:"street"`
	Leaf            string        `json:"leaf"`
	ForecastRoots   int           `json:"forecast_roots"`
	Blocks          int           `json:"arena_blocks"`
	MaxHands        int           `json:"max_hands"`
	Worlds          int           `json:"worlds"`
	Workers         int           `json:"arena_workers"`
	SearchWorkers   int           `json:"search_workers"`
	MaxLikelihood   int           `json:"max_likelihood_rows"`
	MaxDecisions    int           `json:"max_continuation_decisions"`
	DecisionTimeout time.Duration `json:"decision_timeout_ns,omitempty"`
	Blend           float64       `json:"blend"`
	Seed            uint64        `json:"seed"`
	Hypotheses      []string      `json:"opponent_hypothesis_manifests,omitempty"`
}

type SearchAuditReport struct {
	Run        string             `json:"source_run"`
	Checkpoint string             `json:"checkpoint"`
	Device     string             `json:"device"`
	Options    SearchAuditOptions `json:"options"`
	Hypotheses []LearnedOpponent  `json:"opponent_hypotheses,omitempty"`
	Results    search.AuditReport `json:"results"`
	Seconds    float64            `json:"seconds"`
}

func AuditSearch(ctx context.Context, o SearchAuditOptions) (SearchAuditReport, error) {
	var out SearchAuditReport
	street, ok := map[string]int{"preflop": 0, "flop": 1, "turn": 2, "river": 3}[o.Street]
	if !ok || o.Manifest == "" || o.Python == "" || o.Leaf != "chips" && o.Leaf != "tournament" {
		return out, fmt.Errorf("a source manifest, Python, valid street and leaf method are required")
	}
	if len(o.Hypotheses) != 0 && (len(o.Hypotheses) != 2 || o.ForecastRoots != 0) {
		return out, fmt.Errorf("consensus requires two hypothesis manifests and --forecast-roots 0")
	}
	composition, ok := map[string]int{"random": 0, "pressure": 1, "tight": 2, "mirror-hu": 3, "mirror-3max": 4}[o.Lineup]
	if !ok {
		return out, fmt.Errorf("unknown search audit lineup %q", o.Lineup)
	}
	cfg := search.AuditConfig{Street: street, MaxHands: o.MaxHands, Workers: o.Workers,
		ForecastRoots: o.ForecastRoots, ArenaBlocks: o.Blocks, Seed: o.Seed,
		Search: rollout.Config{Worlds: o.Worlds, Workers: o.SearchWorkers, MaxLikelihood: o.MaxLikelihood,
			MaxDecisions: o.MaxDecisions, Tournament: o.Leaf == "tournament", Seed: poker.Seed(o.Seed, 803),
			Timeout: o.DecisionTimeout, Blend: o.Blend}}
	if err := cfg.Validate(); err != nil {
		return out, err
	}
	source, err := readPolicyAuditManifest(o.Manifest)
	if err != nil {
		return out, err
	}
	h := source.Status.History
	if o.Generation == 0 {
		o.Generation = len(h)
	}
	if o.Generation < 1 || o.Generation > len(h) || h[o.Generation-1].Iteration != o.Generation {
		return out, fmt.Errorf("selected generation is not present")
	}
	m := h[o.Generation-1].Policy.GetModel()
	if m.GetHead() != "policy" {
		return out, fmt.Errorf("selected generation has no Policy")
	}
	objects, err := verifyBenchModels(ctx, source, []*wire.Model{m})
	if err != nil {
		return out, err
	}
	rivals, err := loadLearnedOpponents(ctx, source, o.Hypotheses)
	if err != nil {
		return out, err
	}
	hub := neural.NewHub()
	if err := setPolicyAuditSources(hub, objects, []*wire.Model{m}, rivals); err != nil {
		return out, err
	}
	b := neural.NewBatcher(ctx, auditBatchConfig(), hub.Infer)
	defer b.Close()
	device, stop, err := startAuditWorker(ctx, hub, o.Python, o.Device, 1+len(rivals))
	if err != nil {
		return out, err
	}
	defer stop()
	t := time.Now()
	policy := cfr.Network(b, m)
	lineups := append(cfr.Baselines(),
		cfr.Lineup{Name: "mirror HU", Opponent: [2]cfr.Agent{policy}, HeadsUp: true},
		cfr.Lineup{Name: "mirror 3-max", Opponent: [2]cfr.Agent{policy, policy}})
	var hypotheses []cfr.Agent
	var provenance []LearnedOpponent
	if len(rivals) != 0 {
		hypotheses = append(hypotheses, policy)
		for _, r := range rivals {
			hypotheses = append(hypotheses, cfr.Network(b, r.model))
			provenance = append(provenance, r.LearnedOpponent)
		}
	}
	report, err := search.AuditWithHypotheses(ctx, source.Rules, lineups[composition], policy, cfg, hypotheses)
	if err != nil {
		return out, err
	}
	return SearchAuditReport{Run: source.Status.Run, Checkpoint: m.Id, Device: device, Options: o,
		Hypotheses: provenance, Results: report, Seconds: time.Since(t).Seconds()}, nil
}
