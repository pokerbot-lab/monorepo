package lab

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strings"
	"time"

	"pokerlab/internal/cfr"
	"pokerlab/internal/leafvalue"
	"pokerlab/internal/neural"
	"pokerlab/internal/poker"
	"pokerlab/internal/wire"
)

type LeafValueOptions struct {
	Manifest       string   `json:"manifest"`
	Generation     int      `json:"generation"`
	Directory      string   `json:"directory"`
	Python         string   `json:"python"`
	Device         string   `json:"device"`
	TrainRoots     int      `json:"train_roots_per_geometry"`
	CalRoots       int      `json:"calibration_roots_per_geometry"`
	TestRoots      int      `json:"test_roots_per_geometry"`
	ThreeMaxFactor int      `json:"mirror_three_max_start_multiplier"`
	TrainReplays   int      `json:"train_replays"`
	TestReplays    int      `json:"test_replays"`
	Steps          int      `json:"steps"`
	Workers        int      `json:"workers"`
	Seed           uint64   `json:"seed"`
	CompareMixture bool     `json:"compare_profile_mixture,omitempty"`
	Opponents      []string `json:"opponent_manifests,omitempty"`
}

type LeafValueArm struct {
	Checkpoint  *wire.Trained         `json:"value_checkpoint"`
	Dataset     []string              `json:"training_parquet"`
	Calibration leafvalue.Calibration `json:"calibration"`
	Mirror      leafvalue.Quality     `json:"heldout_mirror"`
	Shifted     leafvalue.Quality     `json:"heldout_shifted"`
	Learned     *leafvalue.Quality    `json:"heldout_learned,omitempty"`
}

type LeafValueMixtureReport struct {
	LeafValueArm
	TrainingStyles []string                `json:"training_styles"`
	MirrorFraction float64                 `json:"mirror_roster_probability"`
	MirrorDelta    leafvalue.PairedQuality `json:"paired_vs_self_play_on_mirror"`
	ShiftedDelta   leafvalue.PairedQuality `json:"paired_vs_self_play_on_shifted"`
	LearnedDelta   leafvalue.PairedQuality `json:"paired_vs_self_play_on_learned"`
}

type LeafValueReport struct {
	LeafValueArm
	Protocol    string                  `json:"protocol"`
	SourceRun   string                  `json:"source_run"`
	Profile     string                  `json:"frozen_policy_checkpoint"`
	Options     LeafValueOptions        `json:"options"`
	Devices     [2]string               `json:"devices"` // collection, fit / prediction
	ArtifactDir string                  `json:"artifact_directory"`
	TrainRoots  [poker.Seats + 1]int    `json:"train_boundaries_by_active_seats"`
	Rivals      []LearnedOpponent       `json:"learned_opponents,omitempty"`
	Mixture     *LeafValueMixtureReport `json:"profile_mixture,omitempty"`
	Seconds     float64                 `json:"seconds"`
}

// Use disjoint streams for training, calibration and both held-out
// ensembles. Never derive a label from the captured hand's private state.
const (
	valueTrainSplit = iota
	valueCalSplit
	valueMirrorSplit
	valueShiftSplit
	valueLearnedSplit
)

func leafValueAttempts(split, roots, factor int) int {
	if split == valueShiftSplit || split == valueLearnedSplit {
		return 2 * roots // Do not change the shifted holdout composition.
	}
	return roots * (1 + factor)
}

func leafValueRoot(root, roots int) (seats, index int, threeOnly bool) {
	if root < 2*roots {
		return 2 + root%2, root / 2, false
	}
	// New roots have non-overlapping indices. Filter by public geometry
	// before generating a winner label, not by outcome or predicted error.
	return 3, root - roots, true
}

func valueLearnedLineup(a, b cfr.Agent, seats, index int) [2]cfr.Agent {
	// Keep all six combinations of seat rotation and HU starting stack
	// (or 3-Max seat rotation and opponent ordering) within each lineup.
	if seats == 2 {
		return [2]cfr.Agent{[2]cfr.Agent{a, b}[index/6%2]}
	}
	return [3][2]cfr.Agent{{a, a}, {a, b}, {b, b}}[index/6%3]
}

const mirrorRosterProbability = .5

func valueMixtureRoster(policy cfr.Agent, styles []cfr.Agent, key uint64) [2]cfr.Agent {
	rng := poker.RNG(poker.Seed(key, 9))
	if rng.Float64() < mirrorRosterProbability {
		return [2]cfr.Agent{policy, policy}
	}
	return [2]cfr.Agent{styles[rng.IntN(len(styles))], styles[rng.IntN(len(styles))]}
}

func AuditLeafValue(ctx context.Context, o LeafValueOptions) (LeafValueReport, error) {
	var out LeafValueReport
	if o.Manifest == "" || o.Directory == "" || o.Python == "" || o.Workers < 1 || o.Workers > 256 ||
		o.TrainRoots < 1 || o.TrainRoots > 20000 || o.CalRoots < 2 || o.CalRoots > 8192 ||
		o.TestRoots < 2 || o.TestRoots > 8192 || o.ThreeMaxFactor < 1 || o.ThreeMaxFactor > 16 ||
		o.TrainReplays < 1 || o.TrainReplays > 32 ||
		o.TestReplays < 2 || o.TestReplays > 64 || o.Steps < 1 || o.Steps > 10000 {
		return out, fmt.Errorf("invalid leaf Value audit settings")
	}
	if (o.CompareMixture && len(o.Opponents) != 2) || (!o.CompareMixture && len(o.Opponents) != 0) {
		return out, fmt.Errorf("profile mixture comparison requires exactly two independent learned opponent manifests")
	}
	t0 := time.Now()
	source, err := readPolicyAuditManifest(o.Manifest)
	if err != nil {
		return out, err
	}
	h := source.Status.History
	if o.Generation == 0 {
		o.Generation = len(h)
	}
	if o.Generation < 1 || o.Generation > len(h) || h[o.Generation-1].Iteration != o.Generation {
		return out, fmt.Errorf("selected generation is not published")
	}
	m := h[o.Generation-1].Policy.GetModel()
	if m.GetHead() != "policy" {
		return out, fmt.Errorf("leaf audit requires a frozen Policy")
	}
	objects, err := verifyBenchModels(ctx, source, []*wire.Model{m})
	if err != nil {
		return out, err
	}
	rivals, err := loadLearnedOpponents(ctx, source, o.Opponents)
	if err != nil {
		return out, err
	}
	base, err := filepath.Abs(o.Directory)
	if err != nil {
		return out, err
	}
	if err := os.MkdirAll(base, 0755); err != nil {
		return out, err
	}
	dir, err := os.MkdirTemp(base, "leaf-value-")
	if err != nil {
		return out, err
	}
	out = LeafValueReport{Protocol: "fresh-boundary-heldout-v1", SourceRun: source.Status.Run, Profile: m.Id, Options: o, ArtifactDir: dir}
	if o.CompareMixture {
		out.Protocol = "paired-continuation-profile-mixture-v1"
		for _, rival := range rivals {
			out.Rivals = append(out.Rivals, rival.LearnedOpponent)
		}
	}
	log.Printf("leaf Value audit: %s; frozen Policy %.12s", dir, m.Id)
	frozenHub := neural.NewHub()
	if err := setPolicyAuditSources(frozenHub, objects, []*wire.Model{m}, rivals); err != nil {
		return out, err
	}
	b := neural.NewBatcher(ctx, auditBatchConfig(), frozenHub.Infer)
	defer b.Close()
	device, stop, err := startAuditWorker(ctx, frozenHub, o.Python, o.Device, 1+len(rivals))
	if err != nil {
		return out, err
	}
	// Stop the remote-policy worker before training the local checkpoint.
	// The frozen model and the local experimental Value therefore never
	// share a remote artifact route or need database/MinIO credentials.
	var stopped bool
	defer func() {
		if !stopped {
			stop()
		}
	}()
	out.Devices[0] = device
	policy := cfr.Network(b, m)
	styleIDs := cfr.TrainingOpponentIDs()
	var styles []cfr.Agent
	for _, id := range styleIDs {
		styles = append(styles, cfr.TrainingOpponent(id))
	}
	var learned [2]cfr.Agent
	for i, r := range rivals {
		learned[i] = cfr.Network(b, r.model)
	}
	type rootLabel struct {
		leaf leafvalue.Captured
		key  uint64
	}
	capture := func(ctx context.Context, split, root, roots int, counts *cfr.Counters) (rootLabel, [2]cfr.Agent, bool, error) {
		seats, index, threeOnly := leafValueRoot(root, roots)
		opp := [2]cfr.Agent{policy, policy}
		if split == valueShiftSplit {
			if seats == 2 {
				opp = [2]cfr.Agent{cfr.Heuristic("tight")}
			} else {
				opp = [2]cfr.Agent{cfr.Heuristic("pushfold"), cfr.Heuristic("pressure")}
			}
		} else if split == valueLearnedSplit {
			opp = valueLearnedLineup(learned[0], learned[1], seats, index)
		}
		key := poker.Seed(o.Seed, 831, uint64(split), uint64(seats), uint64(index))
		leaf, ok, err := leafvalue.Capture(ctx, source.Rules, policy, opp, seats, index, threeOnly, key, counts)
		return rootLabel{leaf, key}, opp, ok, err
	}
	trainGeometry := make([]int, leafValueAttempts(valueTrainSplit, o.TrainRoots, o.ThreeMaxFactor))
	var frozenLeaves []rootLabel
	if o.CompareMixture {
		frozenLeaves = make([]rootLabel, len(trainGeometry))
	}
	var counts cfr.Counters
	budget := cfr.DatasetBudget{Limit: 256 << 20}
	shardSize := max(1, len(trainGeometry)/(4*o.Workers))
	out.Dataset, err = cfr.Shards(ctx, dir, "train", len(trainGeometry), shardSize, o.Workers,
		&counts, &budget, func(ctx context.Context, root int, emit func(cfr.Example) error) error {
			r, opp, ok, err := capture(ctx, valueTrainSplit, root, o.TrainRoots, &counts)
			if err != nil || !ok {
				return err
			}
			trainGeometry[root] = r.leaf.Active()
			if o.CompareMixture {
				frozenLeaves[root] = r
			}
			example, err := r.leaf.Label(ctx, policy, opp, o.TrainReplays, r.key, &counts)
			if err != nil {
				return err
			}
			return example.Emit(emit)
		})
	if err != nil {
		return out, err
	}
	for _, seats := range trainGeometry {
		if seats > 0 {
			out.TrainRoots[seats]++
		}
	}
	total := out.TrainRoots[2] + out.TrainRoots[3]
	log.Printf("leaf training data: %d HU + %d 3-Max boundaries, %d training labels", out.TrainRoots[2], out.TrainRoots[3], total*o.TrainReplays)
	if out.TrainRoots[2] == 0 || out.TrainRoots[3] == 0 {
		return out, fmt.Errorf("training requires both HU and 3-Max nonterminal boundaries")
	}
	if o.CompareMixture {
		out.Mixture = &LeafValueMixtureReport{TrainingStyles: styleIDs[:], MirrorFraction: mirrorRosterProbability}
		out.Mixture.Dataset, err = cfr.Shards(ctx, dir, "train-mixed", len(frozenLeaves), shardSize, o.Workers,
			&counts, &budget, func(ctx context.Context, root int, emit func(cfr.Example) error) error {
				r := frozenLeaves[root]
				if r.leaf.Active() == 0 {
					return nil
				}
				opp := valueMixtureRoster(policy, styles, r.key)
				example, err := r.leaf.Label(ctx, policy, opp, o.TrainReplays, r.key, &counts)
				if err != nil {
					return err
				}
				return example.Emit(emit)
			})
		if err != nil {
			return out, err
		}
		log.Printf("mixed leaf training data: the same %d boundaries and %d labels under a different continuation profile", total, total*o.TrainReplays)
	}
	collect := func(split, n int, name string) ([]leafvalue.Example, error) {
		rows := make([]leafvalue.Example, leafValueAttempts(split, n, o.ThreeMaxFactor))
		err := cfr.Parallel(ctx, len(rows), o.Workers, func(ctx context.Context, root int) error {
			r, opp, ok, err := capture(ctx, split, root, n, &counts)
			if err != nil || !ok {
				return err
			}
			if o.CompareMixture && split == valueCalSplit {
				opp = valueMixtureRoster(policy, styles, r.key)
			}
			rows[root], err = r.leaf.Label(ctx, policy, opp, o.TestReplays, r.key, &counts)
			return err
		})
		if err != nil {
			return nil, err
		}
		kept := rows[:0]
		for _, r := range rows {
			if r.Replays() > 0 {
				kept = append(kept, r)
			}
		}
		if len(kept) == 0 {
			return nil, fmt.Errorf("%s captured no nonterminal boundaries", name)
		}
		log.Printf("leaf %s labels: %d boundaries × %d fresh continuations", name, len(kept), o.TestReplays)
		return kept, nil
	}
	cal, err := collect(valueCalSplit, o.CalRoots, "calibration")
	if err != nil {
		return out, err
	}
	mirror, err := collect(valueMirrorSplit, o.TestRoots, "mirror holdout")
	if err != nil {
		return out, err
	}
	shift, err := collect(valueShiftSplit, o.TestRoots, "shifted holdout")
	if err != nil {
		return out, err
	}
	var learnedRows []leafvalue.Example
	if o.CompareMixture {
		learnedRows, err = collect(valueLearnedSplit, o.TestRoots, "learned holdout")
		if err != nil {
			return out, err
		}
	}
	b.Close()
	stop()
	stopped = true

	hub := neural.NewHub()
	valueBatch := neural.NewBatcher(ctx, auditBatchConfig(), hub.Infer)
	defer valueBatch.Close()
	device, stopValue, err := startAuditWorker(ctx, hub, o.Python, o.Device, 1)
	if err != nil {
		return out, err
	}
	defer stopValue()
	out.Devices[1] = device
	type evaluation [3][]leafvalue.Prediction
	evaluateArm := func(arm *LeafValueArm, name, profile string) (evaluation, error) {
		var scores evaluation
		path := filepath.Join(dir, name+".pt")
		t, err := hub.Train(ctx, &wire.Training{Head: "value", ProfileId: profile, Shards: arm.Dataset, Output: path,
			Seed: poker.Seed(o.Seed, 832), Steps: int32(o.Steps), BatchSize: 64, ReservoirSize: 150000, Width: 128, Blocks: 3},
			func(p *wire.Progress) {
				if p.Step == 1 || p.Step == p.Steps {
					log.Printf("%s AdamW %d/%d: loss %.5f", name, p.Step, p.Steps, p.Loss)
				}
			}, nil)
		if err != nil {
			return scores, err
		}
		a, err := inspectArtifact(ctx, path)
		if err != nil {
			return scores, err
		}
		if t.Seen != int64(total*o.TrainReplays) || t.GetModel().GetId() != a.Digest {
			return scores, fmt.Errorf("leaf training receipt does not match the dataset or saved checkpoint")
		}
		arm.Checkpoint = t
		model, err := cfr.BindBoundaryModel(valueBatch, t.Model, profile)
		if err != nil {
			return scores, err
		}
		predict := func(rows []leafvalue.Example) ([]leafvalue.Prediction, error) {
			p := make([]leafvalue.Prediction, len(rows))
			err := cfr.Parallel(ctx, len(rows), o.Workers, func(ctx context.Context, i int) error {
				raw, err := model.Predict(ctx, rows[i].Boundary)
				p[i] = leafvalue.Prediction{Example: rows[i], Raw: raw}
				return err
			})
			return p, err
		}
		calScores, err := predict(cal)
		if err != nil {
			return scores, err
		}
		arm.Calibration, err = leafvalue.Fit(calScores)
		if err != nil {
			return scores, err
		}
		var quality [3]leafvalue.Quality
		for i, rows := range [3][]leafvalue.Example{mirror, shift, learnedRows} {
			if len(rows) == 0 {
				continue
			}
			scores[i], err = predict(rows)
			if err != nil {
				return scores, err
			}
			quality[i], err = leafvalue.Measure(scores[i], arm.Calibration)
			if err != nil {
				return scores, err
			}
		}
		arm.Mirror, arm.Shifted = quality[0], quality[1]
		if o.CompareMixture {
			arm.Learned = &quality[2]
		}
		return scores, nil
	}
	control, err := evaluateArm(&out.LeafValueArm, "value", m.Id)
	if err != nil {
		return out, err
	}
	if o.CompareMixture {
		h := sha256.Sum256([]byte("leaf-value-mixture-v1:mirror-half:" + m.Id + ":" + strings.Join(styleIDs[:], ":")))
		profile := hex.EncodeToString(h[:])
		mixed, err := evaluateArm(&out.Mixture.LeafValueArm, "value-mixture", profile)
		if err != nil {
			return out, err
		}
		for i, dst := range []*leafvalue.PairedQuality{&out.Mixture.MirrorDelta, &out.Mixture.ShiftedDelta, &out.Mixture.LearnedDelta} {
			*dst, err = leafvalue.Compare(mixed[i], control[i], out.Mixture.Calibration, out.Calibration)
			if err != nil {
				return out, err
			}
		}
	}
	out.Seconds = time.Since(t0).Seconds()
	return out, writeJSON(filepath.Join(dir, "report.json"), out)
}

func auditBatchConfig() neural.Config {
	return neural.Config{BatchSize: 2048, QueueSize: 2048, MaxWait: auditBatchWait, CacheBytes: 256 << 20}
}
