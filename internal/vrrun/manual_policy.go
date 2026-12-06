package vrrun

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"math"
	"strings"

	"pokerlab/internal/ledger"
	"pokerlab/internal/objectstore"
	"pokerlab/internal/vr"
	"pokerlab/internal/vrwire"
)

type PolicyRelease struct {
	Snapshot  SnapshotID      `json:"snapshot"`
	ReplaySHA string          `json:"replay_sha256"`
	Artifact  ledger.Artifact `json:"artifact"`
}

// TrainPolicy publishes a cold-start Π from one committed buffer. The run's
// advisory lock, generation counter and schedules belong only to training.
func TrainPolicy(ctx context.Context, broker *Broker, dsn, bucket, id string, iteration int, scratch string) (PolicyRelease, error) {
	var out PolicyRelease
	if !runIDPattern.MatchString(id) || iteration < 0 || dsn == "" || !objectstore.Requested() {
		return out, fmt.Errorf("manual Π requires a VR run, PostgreSQL and MinIO")
	}
	row, raw, err := ledger.ReadGeneration(ctx, dsn, id, vr.Protocol, iteration)
	if err != nil {
		return out, fmt.Errorf("read committed Π replay: %w", err)
	}
	if iteration == 0 {
		iteration = row.Iteration
	}
	var g Generation
	if err := json.Unmarshal(raw, &g); err != nil {
		return out, err
	}
	p := g.Config
	if g.Iteration != iteration || !shaRE.MatchString(g.PlanSHA) || !shaRE.MatchString(g.Buffers.Digest) ||
		p.PartitionedPi != (g.PiReplay != nil) ||
		p.Recipe.Pi.Steps <= 0 || p.PiBatch <= 0 || p.OptimizerCheckpointEvery < 1 ||
		p.OptimizerCheckpointEvery > p.Recipe.Pi.Steps || g.PiSeen < 1 {
		return out, fmt.Errorf("missing committed Π replay or fit settings")
	}
	out = PolicyRelease{Snapshot: SnapshotID{Run: id, Iteration: iteration}, ReplaySHA: g.Buffers.Digest}
	key := fmt.Sprintf("vr-manual-i%05d", iteration)
	archiveKey := key + "-archive-policy"
	if g.Policy != nil && !strings.HasPrefix(g.Policy.Name, archiveKey+"-") {
		return out, fmt.Errorf("iteration %d already has a published policy", iteration)
	}
	objects, err := objectstore.Open(ctx, id, bucket, false)
	if err != nil {
		return out, err
	}
	db, err := ledger.Open(ctx, dsn)
	if err != nil {
		return out, err
	}
	defer db.Close()
	if err := db.OwnVRPolicy(ctx, id, iteration); err != nil {
		return out, err
	}
	// Another publisher could have completed between the initial lookup and
	// obtaining this separate lock. Re-read before deciding to start work.
	if g.Policy == nil {
		_, latest, err := ledger.ReadGeneration(ctx, dsn, id, vr.Protocol, iteration)
		if err != nil {
			return out, err
		}
		var current struct {
			Policy *ledger.Artifact `json:"policy"`
		}
		if err := json.Unmarshal(latest, &current); err != nil {
			return out, err
		}
		g.Policy = current.Policy
		if g.Policy != nil && !strings.HasPrefix(g.Policy.Name, archiveKey+"-") {
			return out, fmt.Errorf("iteration %d already has a published policy", iteration)
		}
	}
	s := store{db, objects, scratch}
	plan := func(kind string, a ledger.Artifact) inputPlan {
		return inputPlan{Descriptor: g.PlanSHA, Iteration: iteration, Kind: "manual-pi-v1/" + kind, Artifacts: []ledger.Artifact{a}}
	}
	// Copy out of the rotation window before starting a possibly long fit.
	// This task's receipt remains stable on resume even if the original
	// generation has since been garbage-collected.
	replay, err := s.pinPolicyReplay(ctx, key+"-replay", g)
	if err != nil {
		return out, fmt.Errorf("cannot pin replay from iteration %d (only retained buffers can start a release): %w", iteration, err)
	}
	out.ReplaySHA = replay.Digest
	log.Printf("vr manual Π run=%s iteration=%d replay=%s", id, iteration, replay.Digest)
	if g.Policy != nil {
		if err := objects.Verify(ctx, *g.Policy); err != nil {
			return out, err
		}
		out.Artifact, out.Snapshot.SHA256 = *g.Policy, g.Policy.Digest
		if err := db.NotifyVRPolicy(ctx, archiveKey); err != nil {
			return out, err
		}
		_ = objects.RemoveArtifact(ctx, replay.Name)
		return out, nil
	}
	b := p.Recipe.Pi
	for {
		w, err := broker.Wait(ctx)
		if err != nil {
			return out, err
		}
		if !w.coldStart || p.MicroBatch > 0 && !w.logicalBatch || p.ReferenceFit && !w.referenceFit ||
			p.PartitionedPi && !w.partitionedPi || p.OnePass && !w.onePass {
			return out, fmt.Errorf("manual Π requires an updated VR worker")
		}
		archive, err := s.fitPolicy(ctx, w, iteration, g, key, replay.Artifact, plan)
		if err == nil {
			if err := db.NotifyVRPolicy(ctx, archiveKey); err != nil {
				return out, err
			}
			if err := objects.RemoveArtifact(ctx, replay.Name); err != nil {
				log.Printf("vr manual Π published; releasing replay pin: %v", err)
			}
			out.Artifact, out.Snapshot.SHA256 = archive, archive.Digest
			return out, nil
		}
		if !errors.Is(err, errWorkerLost) {
			return out, err
		}
		log.Printf("vr manual Π iteration=%d worker lost; waiting for replacement (fit has %d planned steps)", iteration, b.Steps)
		select {
		case <-ctx.Done():
			return out, ctx.Err()
		case <-w.done:
		}
	}
}

func (s store) fitPolicy(ctx context.Context, w *Worker, iteration int, g Generation, key string,
	replay ledger.Artifact, plan func(string, ledger.Artifact) inputPlan,
) (ledger.Artifact, error) {
	p := g.Config
	r, b := p.Recipe, p.Recipe.Pi
	stored := g.PiReplay.rows(g.PiSeen, r.PiCapacity)
	upper := b.Steps
	if p.OnePass {
		upper, _ = onePassSize(stored, p.PiBatch, b.Steps)
	}
	check := func(res *vrwire.Result) error {
		if p.OnePass {
			if res.Eligible < 1 {
				return fmt.Errorf("manual Π has no eligible observations")
			}
			return checkOnePassFit(res, b, p.PiBatch, res.Eligible, stored, g.PiSeen, 0, false)
		}
		if res.Steps != int32(b.Steps) || res.Seen != g.PiSeen || res.Examples != stored ||
			res.Parameters < int64(b.MinParameters) || res.Parameters > int64(b.MaxParameters) ||
			res.Batch < 1 || res.Batch > int32(p.PiBatch) || math.IsNaN(res.Loss) || math.IsInf(res.Loss, 0) ||
			res.Microbatch != int32(p.MicroBatch) || p.ReferenceFit && res.AdamSteps != res.Steps || p.MicroBatch > 0 &&
			(res.Batch != int32(p.PiBatch) || res.Sampled != int64(b.Steps)*int64(p.PiBatch)) {
			return fmt.Errorf("bad manual Π fit receipt")
		}
		return nil
	}
	fit, err := s.workerTaskWithLimit(ctx, w, key+"-fit-Pi", "pt", plan("fit", replay),
		upper, p.OptimizerCheckpointEvery, p.OnePass, func(io stages) (*vrwire.Request, error) {
			buffers, err := s.download(ctx, replay)
			if err != nil {
				return nil, err
			}
			req := &vrwire.Fit{Plan: io.plan, Output: &vrwire.Weights{Role: "Pi", Iteration: int32(iteration), Shape: head(b)},
				ColdStart: true, ReferenceFit: p.ReferenceFit, OnePass: p.OnePass, PartitionedPi: p.PartitionedPi,
				Seed: p.Seed, Steps: int32(b.Steps), Batch: int32(p.PiBatch),
				LearningRate: p.LearningRate, Alpha: r.Alpha, Gamma: r.Gamma, QCapacity: int32(r.QCapacity), PiCapacity: int32(r.PiCapacity),
				Buffers: buffers, Microbatch: int32(p.MicroBatch),
				Upload: io.output, CheckpointEvery: int32(p.OptimizerCheckpointEvery), CheckpointUpload: io.optimizer,
				ResumeStep: io.step, ResumeCheckpoint: io.resume}
			return &vrwire.Request{Job: &vrwire.Request_Fit{Fit: req}}, nil
		}, func(update *vrwire.Progress) {
			log.Printf("vr manual Π iteration=%d step=%d/%d batch=%d microbatch=%d loss=%.6g",
				iteration, update.Step, update.Steps, update.Batch, update.Microbatch, update.Loss)
		}, check)
	if err != nil {
		return ledger.Artifact{}, err
	}
	if p.OnePass {
		var res vrwire.Result
		if err := json.Unmarshal(fit.Result, &res); err != nil {
			return ledger.Artifact{}, err
		}
		if err := check(&res); err != nil {
			return ledger.Artifact{}, err
		}
	}
	archive, err := s.workerTask(ctx, w, key+"-archive-policy", "pt", plan("archive", fit.Artifact), 0, 0,
		func(io stages) (*vrwire.Request, error) {
			model, err := s.model(ctx, p, "Pi", iteration, fit.Artifact)
			if err != nil {
				return nil, err
			}
			return &vrwire.Request{Job: &vrwire.Request_Release{Release: &vrwire.Release{Pi: model, Upload: io.output}}}, nil
		}, nil, func(*vrwire.Result) error { return nil })
	return archive.Artifact, err
}
