package lab

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"
	"github.com/pokerbot-lab/poker-core/solver"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/river"
	"pokerlab/internal/wire"
)

type RiverForecastOptions struct {
	Manifest        string        `json:"manifest"`
	Generation      int           `json:"generation"`
	Python          string        `json:"python"`
	Device          string        `json:"device"`
	Lineup          string        `json:"lineup"`
	Roots           int           `json:"roots"`
	MaxHands        int           `json:"max_hands"`
	Replays         int           `json:"replays"`
	LabelReplays    int           `json:"label_replays"`
	Workers         int           `json:"workers"`
	Seed            uint64        `json:"seed"`
	DecisionTimeout time.Duration `json:"decision_timeout_ns,omitempty"`
}

type RiverForecastReport struct {
	SourceRun  string               `json:"source_run"`
	Checkpoint string               `json:"checkpoint"`
	Device     string               `json:"device"`
	Options    RiverForecastOptions `json:"options"`
	Results    river.ForecastAudit  `json:"results"`
	Seconds    float64              `json:"seconds"`
}

func AuditRiverForecast(ctx context.Context, opt RiverForecastOptions) (RiverForecastReport, error) {
	var out RiverForecastReport
	if opt.Manifest == "" || opt.Python == "" || (opt.Lineup != "mirror" && opt.Lineup != "tight" && opt.Lineup != "pressure") {
		return out, fmt.Errorf("a source manifest, local Python and a valid sandbox lineup are required")
	}
	cfg := river.ForecastAuditConfig{Roots: opt.Roots, LabelReplays: opt.LabelReplays, Concurrent: opt.Workers, MaxHands: opt.MaxHands,
		Forecast: solver.ForecastConfig{Replays: opt.Replays, Workers: 32, MaxLikelihood: 16000, MaxDecisions: 256,
			Seed: poker.Seed(opt.Seed, 763), DecisionTimeout: opt.DecisionTimeout}}
	if err := cfg.Validate(); err != nil {
		return out, err
	}
	data, err := os.ReadFile(opt.Manifest)
	if err != nil {
		return out, err
	}
	var source manifest
	if err := json.Unmarshal(data, &source); err != nil {
		return out, err
	}
	if source.Schema != poker.ObservationVersion || source.Status.Stage != "complete" || !supervisedRunID.MatchString(source.Status.Run) {
		return out, fmt.Errorf("forecast audit requires a completed source run with the current observation format")
	}
	if err := source.Rules.Validate(); err != nil {
		return out, err
	}
	history := source.Status.History
	if opt.Generation == 0 {
		opt.Generation = len(history)
	}
	if opt.Generation < 1 || opt.Generation > len(history) || history[opt.Generation-1].Iteration != opt.Generation {
		return out, fmt.Errorf("selected generation is not present")
	}
	model := history[opt.Generation-1].Policy.GetModel()
	if model.GetHead() != "policy" {
		return out, fmt.Errorf("selected generation has no Policy checkpoint")
	}
	objects, err := verifyBenchModels(ctx, source, []*wire.Model{model})
	if err != nil {
		return out, err
	}
	hub := neural.NewHub()
	if objects != nil {
		hub.SetCheckpointSource(objects.Download)
	}
	b := neural.NewBatcher(ctx, neural.Config{BatchSize: 2048, QueueSize: 2048, MaxWait: time.Millisecond, CacheBytes: 256 << 20}, hub.Infer)
	defer b.Close()
	device, stop, err := startAuditWorker(ctx, hub, opt.Python, opt.Device, 4)
	if err != nil {
		return out, err
	}
	defer stop()
	policy := cfr.Network(b, model)
	opponent := policy
	if opt.Lineup != "mirror" {
		opponent = cfr.Heuristic(opt.Lineup)
	}
	t := time.Now()
	results, err := river.AuditForecast(ctx, source.Rules, cfg, policy, opponent)
	if err != nil {
		return out, err
	}
	return RiverForecastReport{SourceRun: source.Status.Run, Checkpoint: model.Id, Device: device, Options: opt,
		Results: results, Seconds: time.Since(t).Seconds()}, nil
}
