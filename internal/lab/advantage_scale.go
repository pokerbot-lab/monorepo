package lab

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
	"pokerlab/internal/ledger"
	"pokerlab/internal/neural"
	"pokerlab/internal/objectstore"
	"pokerlab/internal/wire"
)

type AdvantageScaleArm struct {
	Architecture PolicyArchitecture `json:"advantage_architecture"`
	Advantage    *wire.Trained      `json:"advantage"`
	Policy       *wire.Trained      `json:"policy"`
	Strategy     DatasetStage       `json:"strategy"`
	StrategyData []ScaleShard       `json:"strategy_shards"`
	Seconds      float64            `json:"seconds"`
}

type AdvantageScaleReport struct {
	Protocol           string               `json:"protocol"`
	Options            PolicyScaleOptions   `json:"options"`
	Run                string               `json:"source_run"`
	ReferenceAdvantage string               `json:"source_advantage"`
	Directory          string               `json:"artifact_directory"`
	Device             string               `json:"device"`
	Seed               uint64               `json:"optimizer_seed"`
	Steps              int                  `json:"advantage_steps"`
	PolicySteps        int                  `json:"policy_steps"`
	BatchSize          int                  `json:"optimizer_minibatch"`
	OpeningQuota       int32                `json:"opening_quota"`
	Replay             []ScaleShard         `json:"ordered_regret_replay"`
	Teachers           []FrozenTeacher      `json:"source_teachers"`
	Roster             []LeagueMember       `json:"frozen_roster,omitempty"`
	Opponents          []LearnedOpponent    `json:"independent_opponents,omitempty"`
	Arms               [2]AdvantageScaleArm `json:"arms"`
	AdvantageResults   []cfr.Score          `json:"large_vs_small_advantage"`
	PolicyResults      []cfr.Score          `json:"policy_from_large_vs_small_advantage"`
	Curve              *AdvantageCurve      `json:"learning_curve,omitempty"`
}

// Advantage scale changes only the capacity of the last admitted teacher.
// Earlier teachers and off-focal behavior (including the current-model
// seats) are fixed, while the focal trajectories can follow their own labels.
func AuditAdvantageScale(ctx context.Context, o PolicyScaleOptions) (AdvantageScaleReport, error) {
	return auditAdvantageSize(ctx, o, 0)
}

func auditAdvantageSize(ctx context.Context, o PolicyScaleOptions, curveBlocks int) (AdvantageScaleReport, error) {
	var out AdvantageScaleReport
	if o.Directory == "" || o.Python == "" || o.Workers < 1 || o.Workers > 512 ||
		o.Blocks < 2 || o.Blocks > 8192 || len(o.Opponents) != 0 && len(o.Opponents) != 2 {
		return out, fmt.Errorf("invalid Advantage scale audit settings")
	}
	source, err := readPolicyAuditManifest(o.Manifest)
	if err != nil {
		return out, err
	}
	history, opt := source.Status.History, source.Options
	if o.Generation == 0 {
		o.Generation = len(history)
	}
	if o.Generation < 1 || o.Generation > min(64, len(history)) {
		return out, fmt.Errorf("no selected published generation")
	}
	g := history[o.Generation-1]
	pw, pb := opt.policyShape()
	if opt.PopulationSize != 0 || opt.Width != 128 || opt.Blocks != 3 || pw != 256 || pb != 5 || opt.ArtifactBucket == "" ||
		opt.AdvantageCurrentReplayCap != 0 || opt.Steps < 1 || opt.Steps > 4096 || opt.policyStepBudget() < 1 ||
		opt.policyStepBudget() > 4096 || opt.StrategyRoots < 1 || opt.StrategyRoots > 65536 ||
		opt.Workers < 1 || opt.ShardSize < 1 || opt.ShardSize > 4096 ||
		opt.Reservoir < opt.TrainBatch || opt.Reservoir > 1<<30 || opt.TrainBatch < 1 ||
		g.Advantage.GetExamples() < int64(opt.TrainBatch) || !g.admitsTeacher() {
		return out, fmt.Errorf("audit requires a complete rollout run with 128×3 Advantage, 256×5 Policy and an admitted teacher")
	}
	teachers, err := frozenStrategyTeachers(history, o.Generation)
	if err != nil {
		return out, err
	}
	current := teachers[len(teachers)-1].model
	roster, err := frozenStrategyRoster(history, o.Generation, current, opt.LeagueCurrentShare)
	if err != nil {
		return out, err
	}
	var models []*wire.Model
	for _, m := range roster.members {
		models = append(models, m.Model)
	}
	for _, t := range teachers[1:] {
		models = append(models, t.model)
	}
	objects, err := verifyBenchModels(ctx, source, models)
	if err != nil {
		return out, err
	}
	refs, receipts, err := committedAdvantageReplay(ctx, source, o.Generation, objects)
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
	dir, err := os.MkdirTemp(base, "advantage-scale-")
	if err != nil {
		return out, err
	}
	paths, staged, err := stageFrozenShards(ctx, dir, "regret", refs, receipts, objects)
	if err != nil {
		return out, err
	}
	out = AdvantageScaleReport{Protocol: "fixed-regret-advantage-scale-v1", Options: o, Run: source.Status.Run,
		ReferenceAdvantage: current.Id, Directory: dir, Seed: poker.Seed(opt.Seed, 130, uint64(o.Generation)),
		Steps: opt.Steps, PolicySteps: opt.policyStepBudget(), BatchSize: opt.TrainBatch, OpeningQuota: opt.openingQuota(o.Generation),
		Replay: staged, Roster: roster.members}
	for _, t := range teachers {
		out.Teachers = append(out.Teachers, FrozenTeacher{checkpointName(t.model), t.weight})
	}
	for _, r := range rivals {
		out.Opponents = append(out.Opponents, r.LearnedOpponent)
	}
	for i := range out.Arms {
		out.Arms[i].Architecture = [2]PolicyArchitecture{policyArchitecture(128, 3), policyArchitecture(256, 5)}[i]
	}
	if curveBlocks != 0 {
		out.Curve, err = planAdvantageCurve(curveBlocks, opt, g.Advantage.GetSeen())
		if err != nil {
			return out, err
		}
		out.Protocol = "fixed-regret-advantage-steps-by-replay-v1"
	}
	if err := writeJSON(filepath.Join(dir, "plan.json"), out); err != nil {
		return out, err
	}
	for i := 1; i < len(teachers); i++ {
		teachers[i].model, err = stagePolicyModel(ctx, dir, fmt.Sprintf("teacher-%d", i), teachers[i].model, objects)
		if err != nil {
			return out, err
		}
	}
	current = teachers[len(teachers)-1].model
	roster.members = slices.Clone(roster.members)
	for i := range roster.members {
		m := &roster.members[i]
		m.Model, err = stagePolicyModel(ctx, dir, fmt.Sprintf("roster-%d", i), m.Model, objects)
		if err != nil {
			return out, err
		}
	}
	for i := range rivals {
		r := &rivals[i]
		r.model, err = stagePolicyModel(ctx, dir, fmt.Sprintf("rival-%d", i), r.model, r.objects)
		if err != nil {
			return out, err
		}
	}
	hub := neural.NewHub()
	resident := len(models) + len(rivals) + 4
	var flags []string
	if out.Curve != nil {
		resident += len(out.Curve.Points)
		flags = append(flags, "--audit-advantage-replay")
	}
	device, stop, err := startAuditWorker(ctx, hub, o.Python, o.Device, resident, flags...)
	if err != nil {
		return out, err
	}
	defer stop()
	out.Device = device
	// The collection scheduler is held fixed across both arms.
	opt.Workers = min(16, opt.Workers)
	opt.TraverseRolloutWorkers = 0
	opt.Traverser = "inline"
	if out.Curve == nil {
		for i, a := range out.Arms {
			start := time.Now()
			path := filepath.Join(dir, fmt.Sprintf("advantage-%d.pt", i))
			job := advantageAuditJob(out, a.Architecture, paths, path, opt.Reservoir, opt.Steps)
			a.Advantage, err = verifiedLocalFit(ctx, hub, job, g.Advantage.GetSeen())
			if err != nil {
				return out, err
			}
			if i == 0 && a.Advantage.GetModel().GetId() != current.Id {
				return out, fmt.Errorf("128×3 scratch control did not reproduce published Advantage (use its original backend)")
			}
			a.Seconds = time.Since(start).Seconds()
			out.Arms[i] = a
		}
	} else {
		if err := fitAndSelectAdvantageCurve(ctx, &out, source.Rules, paths, g.Advantage.GetSeen(), hub, rivals); err != nil {
			return out, err
		}
	}
	for i, a := range out.Arms {
		start := time.Now()
		armDir := filepath.Join(dir, fmt.Sprintf("arm-%d", i))
		if err := os.Mkdir(armDir, 0700); err != nil {
			return out, err
		}
		b := neural.NewBatcher(ctx, opt.batcherConfig(), hub.Infer)
		r := &run{options: opt, rules: source.Rules, dir: armDir, batcher: b, monitor: NewMonitor("advantage-scale", o.Generation, b)}
		r.budget.Limit = 512 << 20
		armTeachers := slices.Clone(teachers)
		armTeachers[len(armTeachers)-1].model = a.Advantage.GetModel()
		// Prefer the original descriptor for the bit-identical control, so
		// the same ID never maps to different paths in one traversal lease.
		if a.Advantage.GetModel().GetId() == current.Id {
			armTeachers[len(armTeachers)-1].model = current
		}
		plan := r.strategyPlan(o.Generation, strategyTrainDomain, current, armTeachers, roster, &leagueDraws{})
		strategy, err := r.shards(ctx, o.Generation, "advantage-scale", "strategy", opt.StrategyRoots, plan)
		b.Close()
		if err != nil {
			return out, err
		}
		a.Strategy = r.datasetStages[0]
		for _, path := range strategy {
			f, err := inspectArtifact(ctx, path)
			if err != nil {
				return out, err
			}
			a.StrategyData = append(a.StrategyData, ScaleShard{LocalPath: path, SHA256: f.Digest, Bytes: f.Bytes})
		}
		a.Policy, err = verifiedLocalFit(ctx, hub, &wire.Training{Head: "policy", Output: filepath.Join(dir, fmt.Sprintf("policy-%d.pt", i)),
			Shards: strategy, Seed: out.Seed, Steps: int32(out.PolicySteps), BatchSize: int32(out.BatchSize),
			ReservoirSize: int32(opt.Reservoir), Width: 256, Blocks: 5, PolicyLearningRate: opt.PolicyLearningRate},
			int64(a.Strategy.Examples))
		if err != nil {
			return out, err
		}
		a.Seconds += time.Since(start).Seconds()
		out.Arms[i] = a
	}
	b := neural.NewBatcher(ctx, auditBatchConfig(), hub.Infer)
	defer b.Close()
	lineups := advantageAuditLineups(b, rivals)
	domain := uint64(847)
	if out.Curve != nil {
		domain = 872
		if err := confirmAdvantageCurveGain(ctx, &out, source.Rules, b, lineups); err != nil {
			return out, err
		}
	}
	for i, l := range lineups {
		for _, task := range []struct {
			base, candidate *wire.Trained
			results         *[]cfr.Score
		}{
			{out.Arms[0].Advantage, out.Arms[1].Advantage, &out.AdvantageResults},
			{out.Arms[0].Policy, out.Arms[1].Policy, &out.PolicyResults},
		} {
			s, err := cfr.Evaluate(ctx, source.Rules, poker.Seed(o.Seed, domain, uint64(i)), o.Blocks, o.Workers,
				&cfr.Counters{}, cfr.Network(b, task.candidate.Model), cfr.Network(b, task.base.Model), l)
			if err != nil {
				return out, err
			}
			*task.results = append(*task.results, s)
			log.Printf("Advantage scale %s / %s: %+.2f pp", task.base.Model.Head, l.Name, s.DeltaPct)
		}
	}
	return out, writeJSON(filepath.Join(dir, "report.json"), out)
}

func advantageAuditJob(out AdvantageScaleReport, arch PolicyArchitecture, paths []string, path string, pool, steps int) *wire.Training {
	return &wire.Training{Head: "advantage", Output: path, Shards: paths, Seed: out.Seed, Steps: int32(steps),
		BatchSize: int32(out.BatchSize), ReservoirSize: int32(pool), Width: int32(arch.Width),
		Blocks: int32(arch.Layers), AdvantageOpeningQuota: out.OpeningQuota}
}

func advantageAuditLineups(b neural.Predictor, rivals []learnedOpponent) []cfr.Lineup {
	lineups := cfr.Baselines()
	if len(rivals) == 2 {
		for _, l := range learnedLineups(b, rivals) {
			lineups = append(lineups, l.Lineup)
		}
	}
	return lineups
}

func verifiedLocalFit(ctx context.Context, hub *neural.Hub, job *wire.Training, rows int64) (*wire.Trained, error) {
	if rows < int64(job.BatchSize) {
		return nil, fmt.Errorf("%s dataset does not fill a complete AdamW minibatch", job.Head)
	}
	fit, err := hub.Train(ctx, job, nil, nil)
	if err != nil {
		return nil, err
	}
	f, err := inspectArtifact(ctx, job.Output)
	if err != nil {
		return nil, err
	}
	if f.Digest != fit.GetModel().GetId() || fit.GetSeen() != rows ||
		fit.GetExamples() != min(rows, int64(job.ReservoirSize)) || !validOpeningReceipt(fit, job.AdvantageOpeningQuota) {
		return nil, fmt.Errorf("%s fit artifact or training receipt mismatch", job.Head)
	}
	return fit, nil
}

func committedAdvantageReplay(ctx context.Context, source manifest, generation int, objects *objectstore.Store) ([]string, []ledger.Artifact, error) {
	dsn := os.Getenv("POKERLAB_POSTGRES_DSN")
	if dsn == "" || objects == nil {
		return nil, nil, fmt.Errorf("Advantage audit needs Postgres and MinIO receipts")
	}
	store, err := ledger.Open(ctx, dsn)
	if err != nil {
		return nil, nil, err
	}
	defer store.Close()
	if err := store.Own(ctx, source.Status.Run); err != nil {
		return nil, nil, err
	}
	r, err := store.Load(ctx)
	if err != nil {
		return nil, nil, err
	}
	records, err := store.Generations(ctx)
	if err != nil {
		return nil, nil, err
	}
	var original Options
	var rules poker.Rules
	if err := json.Unmarshal(r.Options, &original); err != nil {
		return nil, nil, err
	}
	if err := json.Unmarshal(r.Rules, &rules); err != nil {
		return nil, nil, err
	}
	a, b := source.Options, original
	// Only resume-time settings may be different in a completed manifest.
	for _, o := range []*Options{&a, &b} {
		o.HTTP, o.GRPC, o.Python, o.Traverser, o.Resume = "", "", "", "", ""
		o.WorkerTLS, o.Stay, o.OverridePython, o.OverrideTraverser = Options{}.WorkerTLS, false, false, false
		o.LocalWorkerResident = 0
	}
	if r.State != "complete" || len(records) != len(source.Status.History) || r.Iteration != len(records) ||
		!reflect.DeepEqual(a, b) || !reflect.DeepEqual(rules, source.Rules) {
		return nil, nil, fmt.Errorf("source manifest does not match committed replay recipe")
	}
	for i, raw := range records[:generation] {
		var g Generation
		if err := json.Unmarshal(raw, &g); err != nil {
			return nil, nil, err
		}
		x := source.Status.History[i]
		if g.Iteration != x.Iteration || !slices.Equal(g.RegretShards, x.RegretShards) ||
			g.Advantage.GetModel().GetId() != x.Advantage.GetModel().GetId() ||
			g.Advantage.GetModel().GetPath() != x.Advantage.GetModel().GetPath() ||
			g.Advantage.GetSeen() != x.Advantage.GetSeen() || g.admitsTeacher() != x.admitsTeacher() ||
			!reflect.DeepEqual(g.League, x.League) {
			return nil, nil, fmt.Errorf("generation %d disagrees with committed replay history", i+1)
		}
	}
	assets, err := store.Artifacts(ctx)
	if err != nil {
		return nil, nil, err
	}
	known := make(map[string]ledger.Artifact, len(assets))
	for _, a := range assets {
		known[a.Name] = a
	}
	start := 0
	if original.LeagueSize != 0 {
		start = max(0, generation-original.LeagueReplay)
	}
	var refs []string
	var receipts []ledger.Artifact
	for _, g := range source.Status.History[start:generation] {
		for _, ref := range g.RegretShards {
			receipt, found := known[objects.Name(ref)]
			if !found || filepath.Ext(receipt.Name) != ".parquet" {
				return nil, nil, fmt.Errorf("uncommitted regret shard %s", ref)
			}
			refs, receipts = append(refs, ref), append(receipts, receipt)
		}
	}
	return refs, receipts, nil
}
