package vrrun

import (
	"context"
	"encoding/json"
	"fmt"

	"pokerlab/internal/ledger"
	"pokerlab/internal/vrwire"
)

const piCompactEvery = 64

// The original reservoir represents all rows through the migration. Fresh
// rows form their own reservoir; immutable slot deltas share storage between
// adjacent generations. Parts never contain pointers to raw hand shards.
type piReplay struct {
	History           ledger.Artifact   `json:"history"`
	HistoryIteration  int               `json:"history_iteration"`
	HistoryQCapacity  int               `json:"history_q_capacity"`
	HistoryPiCapacity int               `json:"history_pi_capacity"`
	HistorySeen       int64             `json:"history_seen"`
	Parts             []ledger.Artifact `json:"parts"`
	FeatureEpoch      int               `json:"feature_epoch,omitempty"`
	LifetimeAtReset   int64             `json:"lifetime_at_reset,omitempty"`
}

func (p *piReplay) historyRows() int64 {
	return min(p.HistorySeen, int64(p.HistoryPiCapacity))
}

func (p *piReplay) artifacts() []ledger.Artifact {
	if p == nil {
		return nil
	}
	if p.HistorySeen > 0 {
		return append([]ledger.Artifact{p.History}, p.Parts...)
	}
	return p.Parts
}

func (p *piReplay) rows(seen int64, capacity int) int64 {
	if p == nil {
		return min(seen, int64(capacity))
	}
	history := p.historyRows()
	return history + min(seen-p.LifetimeAtReset-p.HistorySeen, int64(capacity)-history)
}

func (s store) preparePi(ctx context.Context, w *Worker, g, prev *Generation, raw []ledger.Artifact, prefix string) (*piReplay, error) {
	var replay piReplay
	if g.Config.Version == leagueFeatureVersion && prev.Config.Version == leagueCumulativeVersion {
		replay.FeatureEpoch, replay.LifetimeAtReset = g.Iteration, prev.PiSeen
	} else if prev.PiReplay != nil {
		replay = *prev.PiReplay
	} else if prev.PiSeen != 0 {
		replay.History, replay.HistoryIteration, replay.HistorySeen = prev.Buffers, prev.Iteration, prev.PiSeen
		replay.HistoryQCapacity, replay.HistoryPiCapacity = prev.Config.Recipe.QCapacity, prev.Config.Recipe.PiCapacity
	}
	t, p := g.Iteration, g.Config
	capacity := p.Recipe.PiCapacity - int(replay.historyRows())
	if (replay.FeatureEpoch > 0) != (p.Version >= leagueFeatureVersion) {
		return nil, fmt.Errorf("incompatible Pi replay epoch")
	}
	prior, seen := prev.PiSeen-replay.HistorySeen-replay.LifetimeAtReset, g.PiSeen-replay.HistorySeen-replay.LifetimeAtReset
	if capacity < 1 || prior < 0 || seen < prior {
		return nil, fmt.Errorf("invalid split Π reservoir capacity or count")
	}
	compact := seen >= int64(capacity) && len(replay.Parts) >= piCompactEvery
	deps := append([]ledger.Artifact(nil), raw...)
	if compact {
		deps = append(deps, replay.Parts...)
	}
	plan := struct {
		inputPlan
		PreviousSeen int64
		Compact      bool
	}{inputPlan{g.PlanSHA, t, "pi-slots", deps, 0, capacity}, prior, compact}
	validate := func(res *vrwire.Result) error {
		if res.PiSeen != seen {
			return fmt.Errorf("Π delta did not consume the sealed strategy rows")
		}
		return nil
	}
	task, err := s.workerTask(ctx, w, prefix+"-pi-slots", "parquet", plan, 0, 0,
		func(io stages) (*vrwire.Request, error) {
			shards, err := s.signedShards(ctx, g.Shards)
			if err != nil {
				return nil, err
			}
			job := &vrwire.PreparePi{Iteration: int32(t), Seed: p.Seed, Capacity: int32(capacity),
				PreviousSeen: prior, Episodes: int32(p.Recipe.Episodes), Shards: shards,
				Upload: io.output, Compact: compact, League: p.League.Offset != 0, FeatureEpoch: int32(replay.FeatureEpoch)}
			if compact {
				for _, old := range replay.Parts {
					link, err := s.download(ctx, old)
					if err != nil {
						return nil, err
					}
					job.Previous = append(job.Previous, link)
				}
			}
			return &vrwire.Request{Job: &vrwire.Request_PreparePi{PreparePi: job}}, nil
		}, nil, validate)
	if err != nil {
		return nil, err
	}
	var result vrwire.Result
	if err := json.Unmarshal(task.Result, &result); err != nil {
		return nil, err
	}
	if err := validate(&result); err != nil {
		return nil, err
	}
	if compact {
		replay.Parts = []ledger.Artifact{task.Artifact}
	} else {
		replay.Parts = append(append([]ledger.Artifact(nil), replay.Parts...), task.Artifact)
	}
	return &replay, nil
}
