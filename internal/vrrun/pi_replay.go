package vrrun

import (
	"archive/tar"
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"os"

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
	return history + min(seen-p.HistorySeen, int64(capacity)-history)
}

func (s store) preparePi(ctx context.Context, w *Worker, g, prev *Generation, raw []ledger.Artifact, prefix string) (*piReplay, error) {
	var replay piReplay
	if prev.PiReplay != nil {
		replay = *prev.PiReplay
	} else if prev.PiSeen != 0 {
		replay.History, replay.HistoryIteration, replay.HistorySeen = prev.Buffers, prev.Iteration, prev.PiSeen
		replay.HistoryQCapacity, replay.HistoryPiCapacity = prev.Config.Recipe.QCapacity, prev.Config.Recipe.PiCapacity
	}
	t, p := g.Iteration, g.Config
	capacity := p.Recipe.PiCapacity - int(replay.historyRows())
	prior, seen := prev.PiSeen-replay.HistorySeen, g.PiSeen-replay.HistorySeen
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
				Upload: io.output, Compact: compact, League: p.League.Offset != 0}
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

type piBundle struct {
	Format            string `json:"format"`
	Iteration         int    `json:"iteration"`
	Capacity          int    `json:"capacity"`
	HistoryIteration  int    `json:"history_iteration"`
	HistoryQCapacity  int    `json:"history_q_capacity"`
	HistoryPiCapacity int    `json:"history_pi_capacity"`
	HistorySeen       int64  `json:"history_seen"`
	RecentSeen        int64  `json:"recent_seen"`
}

// Only an explicit manual fit builds a single portable bundle. Its copy is
// durable across rotation even if publication is interrupted after pinning.
func (s store) bundlePi(ctx context.Context, f *os.File, g Generation) (any, string, int64, error) {
	p := g.PiReplay
	manifest := piBundle{"pokerlab-vr-pi-bundle-v1", g.Iteration, g.Config.Recipe.PiCapacity,
		p.HistoryIteration, p.HistoryQCapacity, p.HistoryPiCapacity, p.HistorySeen, g.PiSeen - p.HistorySeen}
	body, err := json.Marshal(manifest)
	if err != nil {
		return nil, "", 0, err
	}
	hash := sha256.New()
	tw := tar.NewWriter(io.MultiWriter(f, hash))
	header := func(name string, size int64) error {
		return tw.WriteHeader(&tar.Header{Name: name, Mode: 0600, Size: size})
	}
	copyObject := func(name string, a ledger.Artifact) error {
		if err := header(name, a.Bytes); err != nil {
			return err
		}
		return s.objects.StreamVerified(ctx, a, tw)
	}
	if err := header("manifest.json", int64(len(body))); err != nil {
		return nil, "", 0, err
	}
	if _, err := tw.Write(body); err != nil {
		return nil, "", 0, err
	}
	if p.HistorySeen > 0 {
		if err := copyObject("history.parquet", p.History); err != nil {
			return nil, "", 0, err
		}
	}
	for i, a := range p.Parts {
		if err := copyObject(fmt.Sprintf("recent-%04d.parquet", i), a); err != nil {
			return nil, "", 0, err
		}
	}
	if err := tw.Close(); err != nil {
		return nil, "", 0, err
	}
	info, err := f.Stat()
	if err != nil {
		return nil, "", 0, err
	}
	return manifest, fmt.Sprintf("%x", hash.Sum(nil)), info.Size(), nil
}

func (s store) pinPolicyReplay(ctx context.Context, key string, g Generation) (ledger.Task, error) {
	unlock, err := s.db.LockVRReplay(ctx)
	if err != nil {
		return ledger.Task{}, err
	}
	defer unlock()
	if g.PiReplay != nil {
		return s.localTask(ctx, key, "tar", inputPlan{g.PlanSHA, g.Iteration,
			"manual-pi-v1/replay", g.PiReplay.artifacts(), 0, 0}, func(f *os.File) (any, string, int64, error) {
			return s.bundlePi(ctx, f, g)
		})
	}
	return s.localTask(ctx, key, "parquet", inputPlan{g.PlanSHA, g.Iteration, "manual-pi-v1/replay",
		[]ledger.Artifact{g.Buffers}, 0, 0}, func(f *os.File) (any, string, int64, error) {
		err := s.objects.StreamVerified(ctx, g.Buffers, f)
		return g.Buffers, g.Buffers.Digest, g.Buffers.Bytes, err
	})
}
