package lab

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"time"

	"github.com/parquet-go/parquet-go"
	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
	"pokerlab/internal/ledger"
	"pokerlab/internal/neural"
	"pokerlab/internal/objectstore"
	"pokerlab/internal/wire"
)

type PolicyScaleOptions struct {
	Manifest   string   `json:"manifest"`
	Generation int      `json:"generation"`
	Directory  string   `json:"directory"`
	Python     string   `json:"python"`
	Device     string   `json:"device"`
	Blocks     int      `json:"paired_blocks"`
	Workers    int      `json:"workers"`
	Seed       uint64   `json:"arena_seed"`
	Opponents  []string `json:"opponent_manifests,omitempty"`
}

type PolicyArchitecture struct {
	Width      int `json:"width"`
	Layers     int `json:"layers"`
	Heads      int `json:"attention_heads"`
	Parameters int `json:"expected_parameters"`
}

func policyArchitecture(width, layers int) PolicyArchitecture {
	// TransformerEncoderLayer: attention, two feed-forward affines of
	// width 4*d and two layer norms. The remainder is the embeddings,
	// observation encoders, final layer norm and six-logit Policy head.
	return PolicyArchitecture{width, layers, width / 32,
		layers*(12*width*width+13*width) + 3*width*width + 151*width + 6}
}

type PolicyBatchProbe struct {
	Rows         int     `json:"actual_rows"`
	Repeats      int     `json:"repeats"`
	MedianMillis float64 `json:"median_rpc_ms"`
}

type PolicyScaleArm struct {
	Architecture PolicyArchitecture `json:"architecture"`
	Trained      *wire.Trained      `json:"trained"`
	TrainSeconds float64            `json:"training_seconds"`
	Probes       []PolicyBatchProbe `json:"fixed_batch_probes"`
}

type ScaleShard struct {
	Reference string `json:"reference"`
	LocalPath string `json:"local_path"`
	SHA256    string `json:"sha256"`
	Bytes     int64  `json:"bytes"`
}

type PolicyScaleReport struct {
	Protocol     string             `json:"protocol"`
	Run          string             `json:"source_run"`
	SourcePolicy string             `json:"source_policy"`
	Directory    string             `json:"artifact_directory"`
	Device       string             `json:"device"`
	Options      PolicyScaleOptions `json:"options"`
	Seed         uint64             `json:"optimizer_seed"`
	Steps        int                `json:"optimizer_steps"`
	BatchSize    int                `json:"optimizer_minibatch"`
	Reservoir    int                `json:"reservoir"`
	PolicyRate   float64            `json:"policy_learning_rate_override,omitempty"`
	Shards       []ScaleShard       `json:"strategy_shards"`
	Control      PolicyScaleArm     `json:"control"`
	Target       PolicyScaleArm     `json:"target"`
	Opponents    []LearnedOpponent  `json:"learned_opponents,omitempty"`
	Results      []cfr.Score        `json:"target_vs_control"`
	Seconds      float64            `json:"seconds"`
}

func AuditPolicyScale(ctx context.Context, o PolicyScaleOptions) (PolicyScaleReport, error) {
	var out PolicyScaleReport
	if o.Manifest == "" || o.Python == "" || o.Directory == "" || o.Blocks < 2 || o.Blocks > 8192 ||
		o.Workers < 1 || o.Workers > 512 || len(o.Opponents) != 0 && len(o.Opponents) != 2 {
		return out, fmt.Errorf("invalid Policy scale audit settings")
	}
	t0 := time.Now()
	source, err := readPolicyAuditManifest(o.Manifest)
	if err != nil {
		return out, err
	}
	if o.Generation == 0 {
		o.Generation = len(source.Status.History)
	}
	if o.Generation < 1 || o.Generation > len(source.Status.History) {
		return out, fmt.Errorf("selected generation is not present")
	}
	g := source.Status.History[o.Generation-1]
	model := g.Policy.GetModel()
	opt := source.Options
	if opt.PopulationSize != 0 {
		return out, fmt.Errorf("Policy scale expects a single-learner corpus")
	}
	width, layers := opt.policyShape()
	steps := opt.policyStepBudget()
	if g.Iteration != o.Generation || model.GetHead() != "policy" || len(g.StrategyShards) == 0 || g.Policy.GetPolicyInitialized() ||
		!(width == 128 && layers == 3 || width == 256 && layers == 5) ||
		steps < 1 || opt.TrainBatch < 1 || opt.Reservoir < opt.TrainBatch ||
		max(steps, opt.TrainBatch, opt.Reservoir) > 1<<30 {
		return out, fmt.Errorf("scale audit requires a published 128×3 or 256×5 scratch Policy with its original Strategy data and training budget")
	}
	// Learning from local, verified copies avoids granting the offline
	// worker database or object-store credentials. The source is read only.
	var objects *objectstore.Store
	if opt.ArtifactBucket != "" {
		objects, err = objectstore.Open(ctx, source.Status.Run, opt.ArtifactBucket, false)
		if err != nil {
			return out, err
		}
	}
	receipts, err := scaleReceipts(ctx, source, g, objects)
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
	dir, err := os.MkdirTemp(base, "policy-scale-")
	if err != nil {
		return out, err
	}
	out = PolicyScaleReport{Protocol: "frozen-policy-scale-v1", Run: source.Status.Run, SourcePolicy: model.Id,
		Directory: dir, Options: o, Seed: poker.Seed(opt.Seed, 130, uint64(o.Generation)),
		Steps: steps, BatchSize: opt.TrainBatch, Reservoir: opt.Reservoir, PolicyRate: opt.PolicyLearningRate}
	log.Printf("Policy scale audit: %s; frozen generation %d, Policy %.12s", dir, o.Generation, model.Id)
	paths, shards, err := stagePolicyShards(ctx, dir, g.StrategyShards, receipts, objects)
	if err != nil {
		return out, err
	}
	out.Shards = shards
	for i := range rivals {
		r := &rivals[i]
		out.Opponents = append(out.Opponents, r.LearnedOpponent)
		m, err := stagePolicyModel(ctx, dir, fmt.Sprintf("opponent-%d", i), r.model, r.objects)
		if err != nil {
			return out, err
		}
		r.model = m
	}
	probe, err := policyProbeRows(paths, 2048)
	if err != nil {
		return out, err
	}
	hub := neural.NewHub()
	device, stop, err := startAuditWorker(ctx, hub, o.Python, o.Device, 2+len(rivals))
	if err != nil {
		return out, err
	}
	defer stop()
	out.Device = device
	for i, arm := range []*PolicyScaleArm{&out.Control, &out.Target} {
		arm.Architecture = [2]PolicyArchitecture{policyArchitecture(128, 3), policyArchitecture(256, 5)}[i]
		a := arm.Architecture
		path := filepath.Join(dir, fmt.Sprintf("policy-%dx%d.pt", a.Width, a.Layers))
		trainStart := time.Now()
		arm.Trained, err = hub.Train(ctx, &wire.Training{Head: "policy", Shards: paths, Output: path,
			Seed: out.Seed, Steps: int32(out.Steps), BatchSize: int32(out.BatchSize), ReservoirSize: int32(out.Reservoir),
			Width: int32(a.Width), Blocks: int32(a.Layers), PolicyLearningRate: out.PolicyRate}, func(p *wire.Progress) {
			if p.Step == 1 || p.Step == p.Steps {
				log.Printf("Policy %dx%d AdamW %d/%d: loss %.5f", a.Width, a.Layers, p.Step, p.Steps, p.Loss)
			}
		}, nil)
		if err != nil {
			return out, err
		}
		arm.TrainSeconds = time.Since(trainStart).Seconds()
		file, err := inspectArtifact(ctx, path)
		if err != nil {
			return out, err
		}
		if file.Digest != arm.Trained.GetModel().GetId() || arm.Trained.Seen != g.Policy.GetSeen() ||
			arm.Trained.Examples != g.Policy.GetExamples() || arm.Trained.GetPolicyInitialized() {
			return out, fmt.Errorf("Policy %dx%d training did not match the published dataset and scratch recipe", a.Width, a.Layers)
		}
	}
	for _, arm := range []*PolicyScaleArm{&out.Control, &out.Target} {
		for _, n := range []int{128, 1024, 2048} {
			if n > len(probe) {
				continue
			}
			p, err := probePolicyRPC(ctx, hub, arm.Trained.Model, probe[:n])
			if err != nil {
				return out, err
			}
			arm.Probes = append(arm.Probes, p)
		}
	}

	b := neural.NewBatcher(ctx, auditBatchConfig(), hub.Infer)
	defer b.Close()
	challenger, control := cfr.Network(b, out.Target.Trained.Model), cfr.Network(b, out.Control.Trained.Model)
	lineups := cfr.Baselines()
	if len(rivals) == 2 {
		for _, l := range learnedLineups(b, rivals) {
			lineups = append(lineups, l.Lineup)
		}
	}
	for i, l := range lineups {
		score, err := cfr.Evaluate(ctx, source.Rules, poker.Seed(o.Seed, 841, uint64(i)), o.Blocks, o.Workers,
			&cfr.Counters{}, challenger, control, l)
		if err != nil {
			return out, err
		}
		log.Printf("Policy scale / %s: %+.2f pp", l.Name, score.DeltaPct)
		out.Results = append(out.Results, score)
	}
	out.Seconds = time.Since(t0).Seconds()
	return out, writeJSON(filepath.Join(dir, "report.json"), out)
}

func stagePolicyModel(ctx context.Context, dir, name string, m *wire.Model, objects *objectstore.Store) (*wire.Model, error) {
	if objects == nil {
		return m, nil
	}
	path := filepath.Join(dir, name+".pt")
	if err := stageScaleCopy(ctx, path, func(dst io.Writer) error {
		return objects.StreamRegistered(ctx, m.Path, dst)
	}, m.Id, 0); err != nil {
		return nil, err
	}
	return &wire.Model{Id: m.Id, Head: m.Head, Path: path, ProfileId: m.ProfileId, ExactBlindClock: m.ExactBlindClock,
		StableAdvantageInference: m.StableAdvantageInference}, nil
}

func stagePolicyShards(ctx context.Context, dir string, refs []string, receipts []ledger.Artifact,
	objects *objectstore.Store,
) ([]string, []ScaleShard, error) {
	return stageFrozenShards(ctx, dir, "strategy", refs, receipts, objects)
}

func stageFrozenShards(ctx context.Context, dir, kind string, refs []string, receipts []ledger.Artifact,
	objects *objectstore.Store,
) ([]string, []ScaleShard, error) {
	if len(refs) == 0 || len(refs) != len(receipts) {
		return nil, nil, fmt.Errorf("missing frozen %s shard receipts", kind)
	}
	const maxInputBytes = 2 << 30
	var paths []string
	var shards []ScaleShard
	var inputBytes int64
	for i, receipt := range receipts {
		if receipt.Bytes <= 0 || receipt.Bytes > maxInputBytes-inputBytes {
			return nil, nil, fmt.Errorf("frozen %s data exceeds the 2 GiB audit input budget", kind)
		}
		inputBytes += receipt.Bytes
		ref := refs[i]
		path := filepath.Join(dir, fmt.Sprintf("%s-%05d.parquet", kind, i))
		err := stageScaleCopy(ctx, path, func(dst io.Writer) error {
			if objects != nil {
				return objects.StreamVerified(ctx, receipt, dst)
			}
			f, err := os.Open(ref)
			if err != nil {
				return err
			}
			defer f.Close()
			_, err = io.Copy(dst, contextReader{ctx, io.LimitReader(f, receipt.Bytes+1)})
			return err
		}, receipt.Digest, receipt.Bytes)
		if err != nil {
			return nil, nil, err
		}
		paths = append(paths, path)
		shards = append(shards, ScaleShard{ref, path, receipt.Digest, receipt.Bytes})
	}
	return paths, shards, nil
}

func scaleReceipts(ctx context.Context, source manifest, g Generation, objects *objectstore.Store) ([]ledger.Artifact, error) {
	var out []ledger.Artifact
	if objects == nil {
		for _, path := range g.StrategyShards {
			if !filepath.IsAbs(path) || !strings.HasSuffix(path, ".parquet") {
				return nil, fmt.Errorf("invalid local Strategy path")
			}
			a, err := inspectArtifact(ctx, path)
			if err != nil {
				return nil, err
			}
			out = append(out, a)
		}
		return out, nil
	}
	dsn := os.Getenv("POKERLAB_POSTGRES_DSN")
	if dsn == "" {
		return nil, fmt.Errorf("MinIO scale audit requires PostgreSQL strategy receipts")
	}
	store, err := ledger.Open(ctx, dsn)
	if err != nil {
		return nil, err
	}
	defer store.Close()
	if err := store.Own(ctx, source.Status.Run); err != nil {
		return nil, err
	}
	r, err := store.Load(ctx)
	if err != nil {
		return nil, err
	}
	records, err := store.Generations(ctx)
	if err != nil {
		return nil, err
	}
	if r.State != "complete" || len(records) != r.Iteration || g.Iteration > len(records) {
		return nil, fmt.Errorf("Strategy generation is not committed in PostgreSQL")
	}
	var committed Generation
	var opt Options
	var rules poker.Rules
	if err := json.Unmarshal(records[g.Iteration-1], &committed); err != nil {
		return nil, err
	}
	if err := json.Unmarshal(r.Options, &opt); err != nil {
		return nil, err
	}
	if err := json.Unmarshal(r.Rules, &rules); err != nil {
		return nil, err
	}
	s := source.Options
	if !reflect.DeepEqual(source.Rules, rules) || !slices.Equal(g.StrategyShards, committed.StrategyShards) ||
		g.Policy.GetModel().GetId() != committed.Policy.GetModel().GetId() ||
		g.Policy.GetSeen() != committed.Policy.GetSeen() || g.Policy.GetExamples() != committed.Policy.GetExamples() ||
		s.Seed != opt.Seed || s.Width != opt.Width || s.Blocks != opt.Blocks || s.Steps != opt.Steps ||
		s.TrainBatch != opt.TrainBatch || s.Reservoir != opt.Reservoir || s.ArtifactBucket != opt.ArtifactBucket ||
		s.PolicyWidth != opt.PolicyWidth || s.PolicyBlocks != opt.PolicyBlocks ||
		s.PolicySteps != opt.PolicySteps || s.PolicyLearningRate != opt.PolicyLearningRate {
		return nil, fmt.Errorf("scale audit manifest does not match committed Strategy and training options")
	}
	as, err := store.Artifacts(ctx)
	if err != nil {
		return nil, err
	}
	known := make(map[string]ledger.Artifact, len(as))
	for _, a := range as {
		known[a.Name] = a
	}
	for _, ref := range g.StrategyShards {
		name := objects.Name(ref)
		a, ok := known[name]
		if !ok || !strings.HasSuffix(name, ".parquet") {
			return nil, fmt.Errorf("uncommitted Strategy artifact: %s", ref)
		}
		out = append(out, a)
	}
	return out, nil
}

func stageScaleCopy(ctx context.Context, path string, write func(io.Writer) error, sha string, size int64) error {
	f, err := os.CreateTemp(filepath.Dir(path), ".scale-input-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	defer f.Close()
	if err := write(f); err != nil {
		return err
	}
	if err := f.Sync(); err != nil {
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	a, err := inspectArtifact(ctx, f.Name())
	if err != nil {
		return err
	}
	if a.Digest != sha || size > 0 && a.Bytes != size {
		return fmt.Errorf("frozen input digest or size differs: %s", path)
	}
	return os.Link(f.Name(), path) // fail rather than overwrite an audit input
}

func policyProbeRows(paths []string, maxRows int) ([][]byte, error) {
	var obs [][]byte
	for _, path := range paths {
		if len(obs) >= maxRows {
			break
		}
		err := func() error {
			f, err := os.Open(path)
			if err != nil {
				return err
			}
			defer f.Close()
			stat, err := f.Stat()
			if err != nil {
				return err
			}
			p, err := parquet.OpenFile(f, stat.Size())
			if err != nil {
				return err
			}
			r := parquet.NewGenericReader[cfr.Example](p)
			defer r.Close()
			b := make([]cfr.Example, min(maxRows-len(obs), 256))
			for len(obs) < maxRows {
				n, err := r.Read(b[:min(len(b), maxRows-len(obs))])
				if err != nil && !errors.Is(err, io.EOF) {
					return err
				}
				for _, e := range b[:n] {
					obs = append(obs, slices.Clone(e.Observation))
				}
				if err == io.EOF || n == 0 {
					break
				}
			}
			return nil
		}()
		if err != nil {
			return nil, err
		}
	}
	return obs, nil
}

func probePolicyRPC(ctx context.Context, hub *neural.Hub, m *wire.Model, rows [][]byte) (PolicyBatchProbe, error) {
	const repeats = 3
	if _, err := hub.Infer(ctx, m, rows); err != nil {
		return PolicyBatchProbe{}, err
	}
	times := make([]time.Duration, repeats)
	for i := range times {
		t0 := time.Now()
		if _, err := hub.Infer(ctx, m, rows); err != nil {
			return PolicyBatchProbe{}, err
		}
		times[i] = time.Since(t0)
	}
	slices.Sort(times)
	return PolicyBatchProbe{len(rows), repeats, float64(times[repeats/2]) / float64(time.Millisecond)}, nil
}
