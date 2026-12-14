package lab

import (
	"context"
	"fmt"
	"log"
	"math"
	"os"
	"path/filepath"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/wire"
)

type PolicyTuneOptions struct {
	PolicyScaleOptions
	ValidationRoots   int    `json:"validation_roots"`
	ValidationSeed    uint64 `json:"validation_seed"`
	ReferenceManifest string `json:"reference_manifest,omitempty"`
	Reference         int    `json:"reference_generation,omitempty"`
	OmitLatestTeacher bool   `json:"omit_latest_teacher,omitempty"`
	ReplayFactorial   bool   `json:"replay_factorial,omitempty"`
	CoverageRoots     int    `json:"coverage_trajectory_roots,omitempty"`
	CoverageRows      int    `json:"coverage_supplement_rows,omitempty"`
}

type PolicyTuneRecipe struct {
	Name         string  `json:"name"`
	Steps        int     `json:"steps"`
	LearningRate float64 `json:"adamw_learning_rate"`
	override     float64
}

type PolicyTuneArm struct {
	PolicyTuneRecipe
	Trained      *wire.Trained          `json:"trained"`
	TrainSeconds float64                `json:"training_seconds"`
	Overall      *PolicyQuality         `json:"overall"`
	HeadsUp      *PolicyQuality         `json:"heads_up,omitempty"`
	ThreeMax     *PolicyQuality         `json:"three_max,omitempty"`
	DeltaCE      float64                `json:"ce_minus_reference"`
	DeltaCI95    [2]float64             `json:"ce_minus_reference_ci95"`
	Strata       []PolicyStratumQuality `json:"validation_by_geometry_and_street,omitempty"`
}

type FrozenTeacher struct {
	ID     string `json:"id"`
	Weight int    `json:"weight"`
}

type PolicyTuneReport struct {
	Protocol          string                  `json:"protocol"`
	Options           PolicyTuneOptions       `json:"options"`
	Directory         string                  `json:"artifact_directory"`
	SourceRun         string                  `json:"source_run"`
	SourcePolicy      string                  `json:"source_policy"`
	ExternalReference string                  `json:"external_reference,omitempty"`
	Device            string                  `json:"device"`
	Architecture      PolicyArchitecture      `json:"architecture"`
	OptimizerSeed     uint64                  `json:"optimizer_seed"`
	BatchSize         int                     `json:"optimizer_minibatch"`
	Reservoir         int                     `json:"reservoir"`
	Shards            []ScaleShard            `json:"strategy_shards"`
	Teachers          []FrozenTeacher         `json:"teachers"`
	Roster            []LeagueMember          `json:"validation_roster,omitempty"`
	Arms              []PolicyTuneArm         `json:"arms"`
	Selected          string                  `json:"selected_by_validation_ce,omitempty"`
	ArenaArm          string                  `json:"arena_challenger"`
	OmittedTeacher    *FrozenTeacher          `json:"omitted_teacher,omitempty"`
	AblatedStrategy   *DatasetStage           `json:"ablated_strategy_stage,omitempty"`
	AblatedShards     []ScaleShard            `json:"ablated_strategy_shards,omitempty"`
	WeightedShards    []ScaleShard            `json:"weighted_strategy_shards,omitempty"`
	ReplayStrata      []PolicyReplayStratum   `json:"replay_strata,omitempty"`
	FactorialArenas   []PolicyFactorialResult `json:"factorial_arenas,omitempty"`
	Coverage          *PolicyCoverageReplay   `json:"coverage,omitempty"`
	Opponents         []LearnedOpponent       `json:"learned_opponents,omitempty"`
	VsBaseline        []cfr.Score             `json:"selected_vs_frozen_baseline,omitempty"`
	VsReference       []cfr.Score             `json:"selected_vs_external_reference,omitempty"`
	Seconds           float64                 `json:"seconds"`
}

func policyTuneRecipes(steps int, rate float64) ([]PolicyTuneRecipe, error) {
	effective := rate
	if effective == 0 {
		effective = 3e-4
	}
	if steps < 1 || steps > 4096 || !(effective >= 3e-6 && effective <= 5e-3) {
		return nil, fmt.Errorf("tuning requires a baseline budget of 1–4096 steps and an AdamW rate in [3e-6, 5e-3]")
	}
	return []PolicyTuneRecipe{
		{"baseline", steps, effective, rate},
		{"lower-lr", steps, effective / 3, effective / 3},
		{"higher-lr", steps, effective * 2, effective * 2},
		{"longer", steps * 3, effective, rate},
	}, nil
}

func frozenStrategyTeachers(history []Generation, generation int) ([]teacherPlan, error) {
	out := []teacherPlan{{weight: 1}}
	for i, g := range history[:generation] {
		if g.Iteration != i+1 {
			return nil, fmt.Errorf("non-contiguous Policy audit history")
		}
		if g.admitsTeacher() {
			m := g.Advantage.GetModel()
			if m.GetHead() != "advantage" {
				return nil, fmt.Errorf("missing admitted teacher in generation %d", i+1)
			}
			out = append(out, teacherPlan{model: m, weight: i + 2})
		}
	}
	return out, nil
}

func frozenStrategyRoster(history []Generation, generation int, current *wire.Model, share float64) (leagueRoster, error) {
	var roster leagueRoster
	if g := history[generation-1]; g.League != nil {
		roster = leagueRoster{members: g.League.Before, currentShare: share}
		if len(roster.members) > maxLeagueSize || !(share >= 0 && share <= 1) ||
			len(roster.members) > 0 && g.League.DistillID != checkpointName(current) {
			return leagueRoster{}, fmt.Errorf("invalid frozen distillation roster")
		}
		for _, m := range roster.members {
			j := m.Iteration - 1
			if j < 0 || j >= generation-1 || m.Model.GetHead() != "policy" ||
				m.Model.GetId() != history[j].Policy.GetModel().GetId() ||
				m.Model.GetPath() != history[j].Policy.GetModel().GetPath() ||
				m.Model.GetProfileId() != history[j].Policy.GetModel().GetProfileId() {
				return leagueRoster{}, fmt.Errorf("invalid archived Policy in distillation roster")
			}
		}
	}
	return roster, nil
}

func AuditPolicyTune(ctx context.Context, o PolicyTuneOptions) (PolicyTuneReport, error) {
	var out PolicyTuneReport
	if o.Manifest == "" || o.Directory == "" || o.Python == "" || o.Blocks < 2 || o.Blocks > 8192 ||
		o.Workers < 1 || o.Workers > 512 || !o.OmitLatestTeacher && (o.ValidationRoots < 2 || o.ValidationRoots > 8192) ||
		o.ReferenceManifest == "" && o.Reference != 0 || len(o.Opponents) != 0 && len(o.Opponents) != 2 {
		return out, fmt.Errorf("invalid Policy tuning settings")
	}
	if o.ReplayFactorial && (o.OmitLatestTeacher || o.ReferenceManifest != "") {
		return out, fmt.Errorf("replay factorial independently compares all recipes to its unweighted short arm")
	}
	coverage := o.CoverageRoots != 0
	if coverage && o.CoverageRows == 0 {
		o.CoverageRows = 4096
	}
	if coverage && (o.ReplayFactorial || o.OmitLatestTeacher || o.ReferenceManifest != "" ||
		o.CoverageRoots < 1 || o.CoverageRoots > 65536 || o.CoverageRows < 128 || o.CoverageRows > 16384 ||
		o.CoverageRows%128 != 0) || !coverage && o.CoverageRows != 0 {
		return out, fmt.Errorf("coverage is a separate audit; use 1–65536 roots and a supplement of 128–16384 rows divisible by 128")
	}
	start := time.Now()
	source, err := readPolicyAuditManifest(o.Manifest)
	if err != nil {
		return out, err
	}
	history := source.Status.History
	if o.Generation == 0 {
		o.Generation = len(history)
	}
	if o.Generation < 1 || o.Generation > len(history) || o.Generation > 64 {
		return out, fmt.Errorf("choose a published generation up to 64")
	}
	g, opt := history[o.Generation-1], source.Options
	if opt.PopulationSize != 0 {
		return out, fmt.Errorf("Policy tuning expects a single-learner corpus")
	}
	model := g.Policy.GetModel()
	if model.GetHead() != "policy" || g.Policy.GetPolicyInitialized() || len(g.StrategyShards) == 0 ||
		opt.TrainBatch < 1 || opt.Reservoir < opt.TrainBatch || opt.Reservoir > 1<<30 ||
		g.Policy.GetExamples() < int64(opt.TrainBatch) {
		return out, fmt.Errorf("tuning requires a published scratch Policy with a full original minibatch")
	}
	recipes, err := policyTuneRecipes(opt.policyStepBudget(), opt.PolicyLearningRate)
	if err != nil {
		return out, err
	}
	if o.ReplayFactorial {
		w, b := opt.policyShape()
		if w != 256 || b != 5 {
			return out, fmt.Errorf("replay factorial needs the current 256×5 Policy recipe")
		}
		short := recipes[0]
		long, weighted, both := short, short, short
		long.Name, long.Steps = "long-unweighted", 4*short.Steps
		weighted.Name = "short-weighted"
		both.Name, both.Steps = "long-weighted", long.Steps
		recipes = []PolicyTuneRecipe{short, long, weighted, both}
	}
	if coverage {
		w, b := opt.policyShape()
		if w != 256 || b != 5 || opt.Workers < 1 || opt.ShardSize < 1 || opt.ShardSize > 4096 ||
			g.Policy.GetSeen()+int64(o.CoverageRows) > int64(opt.Reservoir) {
			return out, fmt.Errorf("coverage requires a 256×5 Policy with room for the entire augmented replay")
		}
		ordinary, enriched := recipes[0], recipes[0]
		ordinary.Name, enriched.Name = "ordinary-supplement", "postflop-supplement"
		recipes = []PolicyTuneRecipe{recipes[0], ordinary, enriched}
	}
	teachers, err := frozenStrategyTeachers(history, o.Generation)
	if err != nil {
		return out, err
	}
	if o.OmitLatestTeacher {
		width, blocks := opt.policyShape()
		if o.Generation < 2 || !g.admitsTeacher() || width != 256 || blocks != 5 || opt.StrategyRoots < 1 ||
			opt.StrategyRoots > 65536 || opt.ShardSize < 1 || opt.ShardSize > 4096 {
			return out, fmt.Errorf("teacher ablation requires a 256×5 scratch generation with a newly admitted teacher and a bounded Strategy plan")
		}
		o.ValidationRoots = 0
		variant := recipes[0]
		variant.Name = "without-latest-teacher"
		recipes = []PolicyTuneRecipe{recipes[0], variant}
	}
	rawModels := []*wire.Model{model}
	for _, t := range teachers[1:] {
		rawModels = append(rawModels, t.model)
	}
	roster, err := frozenStrategyRoster(history, o.Generation, teachers[len(teachers)-1].model, opt.LeagueCurrentShare)
	if err != nil {
		return out, err
	}
	for _, member := range roster.members {
		rawModels = append(rawModels, member.Model)
	}
	objects, err := verifyBenchModels(ctx, source, rawModels)
	if err != nil {
		return out, err
	}
	receipts, err := scaleReceipts(ctx, source, g, objects)
	if err != nil {
		return out, err
	}
	var external policyAuditControl
	var other []manifest
	if o.ReferenceManifest != "" {
		a := PolicyAuditOptions{ControlManifest: o.ReferenceManifest, Control: o.Reference}
		external, err = resolveAuditControl(ctx, source, &a)
		if err != nil {
			return out, err
		}
		o.Reference = a.Control
		other = append(other, *external.source)
	}
	rivals, err := loadLearnedOpponents(ctx, source, o.Opponents, other...)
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
	dir, err := os.MkdirTemp(base, "policy-tune-")
	if err != nil {
		return out, err
	}
	a := policyArchitecture(256, 5)
	out = PolicyTuneReport{Protocol: "frozen-policy-tune-v1", Options: o, Directory: dir,
		SourceRun: source.Status.Run, SourcePolicy: model.Id, ExternalReference: external.model.GetId(),
		Architecture: a, OptimizerSeed: poker.Seed(opt.Seed, 130, uint64(o.Generation)),
		BatchSize: opt.TrainBatch, Reservoir: opt.Reservoir, Roster: roster.members}
	log.Printf("Policy tuning: %s; generation %d, source %.12s", dir, o.Generation, model.Id)
	paths, shards, err := stagePolicyShards(ctx, dir, g.StrategyShards, receipts, objects)
	if err != nil {
		return out, err
	}
	out.Shards = shards
	var weightedPaths []string
	if o.ReplayFactorial {
		out.Protocol = "policy-steps-and-replay-weight-factorial-v1"
		weightedPaths, out.WeightedShards, out.ReplayStrata, err = stageWeightedPolicyReplay(ctx, dir, paths)
		if err != nil {
			return out, err
		}
	}
	if coverage {
		out.Protocol = "frozen-policy-postflop-coverage-ab-v1"
		out.ArenaArm = recipes[2].Name
	}
	out.Teachers = []FrozenTeacher{{checkpointName(nil), teachers[0].weight}}
	for i := 1; i < len(teachers); i++ {
		t := &teachers[i]
		out.Teachers = append(out.Teachers, FrozenTeacher{t.model.Id, t.weight})
		t.model, err = stagePolicyModel(ctx, dir, fmt.Sprintf("teacher-%02d", i), t.model, objects)
		if err != nil {
			return out, err
		}
	}
	if o.OmitLatestTeacher {
		out.Protocol = "frozen-policy-teacher-ablation-v1"
		out.OmittedTeacher = &out.Teachers[len(out.Teachers)-1]
		out.ArenaArm = recipes[1].Name
	}
	roster.members = append([]LeagueMember(nil), roster.members...)
	for i := range roster.members {
		m := &roster.members[i]
		m.Model, err = stagePolicyModel(ctx, dir, fmt.Sprintf("roster-%d", i), m.Model, objects)
		if err != nil {
			return out, err
		}
	}
	for i := range rivals {
		r := &rivals[i]
		out.Opponents = append(out.Opponents, r.LearnedOpponent)
		r.model, err = stagePolicyModel(ctx, dir, fmt.Sprintf("opponent-%d", i), r.model, r.objects)
		if err != nil {
			return out, err
		}
	}
	if external.model != nil {
		external.model, err = stagePolicyModel(ctx, dir, "external-reference", external.model, external.objects)
		if err != nil {
			return out, err
		}
	}
	if err := writeJSON(filepath.Join(dir, "plan.json"), struct {
		Report  PolicyTuneReport   `json:"plan"`
		Recipes []PolicyTuneRecipe `json:"recipes"`
	}{out, recipes}); err != nil {
		return out, err
	}

	hub := neural.NewHub()
	resident := 12
	if o.ReplayFactorial || coverage {
		resident = 48
	}
	device, stop, err := startAuditWorker(ctx, hub, o.Python, o.Device, min(resident, len(teachers)+len(roster.members)+len(recipes)+len(rivals)))
	if err != nil {
		return out, err
	}
	defer stop()
	out.Device = device
	if coverage {
		fresh, err := collectPolicyCoverage(ctx, dir, o, source, hub, teachers, roster)
		if err != nil {
			return out, err
		}
		out.Coverage = &fresh
		if err := writeJSON(filepath.Join(dir, "coverage-receipt.json"), out.Coverage); err != nil {
			return out, err
		}
	}
	var ablated []string
	if o.OmitLatestTeacher {
		regenerated := filepath.Join(dir, "ablated")
		if err := os.Mkdir(regenerated, 0700); err != nil {
			return out, err
		}
		// Keep the committed current model in any off-focal seats. Only
		// remove the last component of the focal teacher mixture.
		opt.Workers = min(16, opt.Workers)
		opt.TraverseRootWorkers = min(128, opt.rootWorkers())
		opt.TraverseRolloutWorkers = 0
		opt.Traverser = "inline"
		b := neural.NewBatcher(ctx, opt.batcherConfig(), hub.Infer)
		r := run{options: opt, rules: source.Rules, dir: regenerated, batcher: b,
			monitor: NewMonitor("teacher-ablation", o.Generation, b)}
		r.budget.Limit = 512 << 20
		var draws leagueDraws
		plan := r.strategyPlan(o.Generation, strategyTrainDomain, teachers[len(teachers)-1].model,
			teachers[:len(teachers)-1], roster, &draws)
		ablated, err = r.shards(ctx, o.Generation, "teacher-ablation", "strategy", opt.StrategyRoots, plan)
		b.Close()
		if err != nil {
			return out, err
		}
		out.AblatedStrategy = &r.datasetStages[0]
		if out.AblatedStrategy.Examples < uint64(out.BatchSize) {
			return out, fmt.Errorf("ablated Strategy data cannot fill the original AdamW minibatch")
		}
		for _, path := range ablated {
			a, err := inspectArtifact(ctx, path)
			if err != nil {
				return out, err
			}
			out.AblatedShards = append(out.AblatedShards, ScaleShard{LocalPath: path, SHA256: a.Digest, Bytes: a.Bytes})
		}
	}
	for i, recipe := range recipes {
		arm := PolicyTuneArm{PolicyTuneRecipe: recipe}
		path := filepath.Join(dir, recipe.Name+".pt")
		t := time.Now()
		inputs := paths
		wantSeen, wantExamples := g.Policy.GetSeen(), g.Policy.GetExamples()
		if o.OmitLatestTeacher && recipe.Name == out.ArenaArm {
			inputs = ablated
			wantSeen = int64(out.AblatedStrategy.Examples)
			wantExamples = min(int64(out.Reservoir), wantSeen)
		}
		if o.ReplayFactorial && i >= 2 {
			inputs = weightedPaths
		}
		if coverage && i > 0 {
			supplement := [2]string{out.Coverage.Control.Shard.LocalPath, out.Coverage.Postflop.Shard.LocalPath}
			inputs = append(append([]string(nil), paths...), supplement[i-1])
			wantSeen += int64(o.CoverageRows)
			wantExamples = wantSeen
		}
		arm.Trained, err = hub.Train(ctx, &wire.Training{Head: "policy", Shards: inputs, Output: path,
			Seed: out.OptimizerSeed, Steps: int32(recipe.Steps), BatchSize: int32(out.BatchSize),
			ReservoirSize: int32(out.Reservoir), Width: int32(a.Width), Blocks: int32(a.Layers),
			PolicyLearningRate: recipe.override}, nil, nil)
		if err != nil {
			return out, err
		}
		arm.TrainSeconds = time.Since(t).Seconds()
		file, err := inspectArtifact(ctx, path)
		if err != nil {
			return out, err
		}
		if file.Digest != arm.Trained.GetModel().GetId() || arm.Trained.GetSeen() != wantSeen ||
			arm.Trained.GetExamples() != wantExamples || arm.Trained.GetPolicyInitialized() {
			return out, fmt.Errorf("%s did not confirm the frozen input and scratch recipe", recipe.Name)
		}
		log.Printf("Policy tuning %s: %d steps, lr %g, loss %.5f, %.2fs", recipe.Name, recipe.Steps, recipe.LearningRate,
			arm.Trained.Loss, arm.TrainSeconds)
		out.Arms = append(out.Arms, arm)
	}
	if (o.OmitLatestTeacher || o.ReplayFactorial || coverage) && out.Arms[0].Trained.GetModel().GetId() != model.Id {
		return out, fmt.Errorf("control fit did not reproduce the published Policy; use the original training backend")
	}
	b := neural.NewBatcher(ctx, auditBatchConfig(), hub.Infer)
	defer b.Close()
	best := 1 // the ablation arm is predeclared; don't select by another arm's teacher CE
	if !o.OmitLatestTeacher {
		best, err = selectPolicyTune(ctx, o, source.Rules, b, teachers, roster, out.Arms)
		if err != nil {
			return out, err
		}
		out.Selected = out.Arms[best].Name
		receipt := "selection.json"
		if coverage {
			best = 2 // predeclared A/B; CE is diagnostic only
			receipt = "validation.json"
		} else if o.ReplayFactorial {
			receipt = "validation.json" // all recipes go to the arena
		} else {
			out.ArenaArm = out.Selected
		}
		if err := writeJSON(filepath.Join(dir, receipt), out); err != nil {
			return out, err
		}
	}
	lineups := cfr.Baselines()
	if len(rivals) > 0 {
		for _, l := range learnedLineups(b, rivals) {
			lineups = append(lineups, l.Lineup)
		}
	}
	if o.ReplayFactorial {
		base := cfr.Network(b, out.Arms[0].Trained.Model)
		for _, arm := range out.Arms[1:] {
			res := PolicyFactorialResult{Arm: arm.Name}
			for i, l := range lineups {
				s, err := cfr.Evaluate(ctx, source.Rules, poker.Seed(o.Seed, 861, uint64(i)), o.Blocks, o.Workers,
					&cfr.Counters{}, cfr.Network(b, arm.Trained.Model), base, l)
				if err != nil {
					return out, err
				}
				log.Printf("Policy factorial %s / %s: %+.2f pp", arm.Name, l.Name, s.DeltaPct)
				res.Results = append(res.Results, s)
			}
			out.FactorialArenas = append(out.FactorialArenas, res)
		}
		out.Seconds = time.Since(start).Seconds()
		return out, writeJSON(filepath.Join(dir, "report.json"), out)
	}
	picked := cfr.Network(b, out.Arms[best].Trained.Model)
	comparisons := []struct {
		model  *wire.Model
		scores *[]cfr.Score
	}{
		{out.Arms[0].Trained.Model, &out.VsBaseline},
		{external.model, &out.VsReference},
	}
	if coverage {
		comparisons[0].scores = &out.Coverage.VsPublished
		comparisons[1].model, comparisons[1].scores = out.Arms[1].Trained.Model, &out.Coverage.VsControl
	}
	for _, comp := range comparisons {
		if comp.model == nil || !coverage && comp.model.Id == out.Arms[best].Trained.Model.Id {
			continue
		}
		control := cfr.Network(b, comp.model)
		for i, l := range lineups {
			s, err := cfr.Evaluate(ctx, source.Rules, poker.Seed(o.Seed, 843, uint64(i)), o.Blocks, o.Workers,
				&cfr.Counters{}, picked, control, l)
			if err != nil {
				return out, err
			}
			log.Printf("Policy tuning %s vs %.12s / %s: %+.2f pp", out.ArenaArm, comp.model.Id, l.Name, s.DeltaPct)
			*comp.scores = append(*comp.scores, s)
		}
	}
	out.Seconds = time.Since(start).Seconds()
	return out, writeJSON(filepath.Join(dir, "report.json"), out)
}

func selectPolicyTune(ctx context.Context, o PolicyTuneOptions, rules poker.Rules, b neural.Predictor, plan []teacherPlan,
	roster leagueRoster, arms []PolicyTuneArm,
) (int, error) {
	blocks := make([][]policyBlock, len(arms))
	var strata [][][policyStrataCount]policyLoss
	if o.ReplayFactorial || o.CoverageRoots != 0 {
		strata = make([][][policyStrataCount]policyLoss, len(arms))
	}
	for i := range blocks {
		blocks[i] = make([]policyBlock, o.ValidationRoots)
		if strata != nil {
			strata[i] = make([][policyStrataCount]policyLoss, o.ValidationRoots)
		}
	}
	teachers := bindTeachers(b, plan)
	current := plan[len(plan)-1].model
	validation := run{options: Options{Seed: o.ValidationSeed}}
	var counts cfr.Counters
	var draws leagueDraws
	roots := validation.strategyPlan(o.Generation, 842, current, plan, roster, &draws)
	err := cfr.Parallel(ctx, o.ValidationRoots, o.Workers, func(ctx context.Context, i int) error {
		root := roots.root(i)
		var table cfr.Table
		for seat, m := range root.table {
			table[seat] = cfr.Random
			if m != nil {
				table[seat] = cfr.Network(b, m)
			}
		}
		return cfr.VisitStrategyRoot(ctx, rules, root.seed, teachers, table, root.seat, &counts, func(d cfr.StrategyDecision) error {
			for j, arm := range arms {
				v, err := b.Predict(ctx, arm.Trained.Model, d.Observation)
				if err != nil {
					return err
				}
				loss := policyDecisionLoss(d.Target, cfr.FromNetwork(v, d.Legal, true), d.Legal)
				blocks[j][i][0].add(loss)
				blocks[j][i][d.Active].add(loss)
				if strata != nil {
					group, err := policyStratum(d.Active, d.Street)
					if err != nil {
						return err
					}
					strata[j][i][group].add(loss)
				}
			}
			return nil
		})
	})
	if err != nil {
		return 0, err
	}
	best := 0 // earlier recipe wins an exact tie; no arena scores are used
	for i := range arms {
		arm := &arms[i]
		arm.Overall, arm.HeadsUp, arm.ThreeMax = summarizePolicy(blocks[i], 0), summarizePolicy(blocks[i], 2), summarizePolicy(blocks[i], 3)
		if arm.Overall == nil || arm.Overall.Tournaments < 2 || math.IsNaN(arm.Overall.PolicyCE) {
			return 0, fmt.Errorf("unusable Policy tuning holdout")
		}
		arm.DeltaCE, arm.DeltaCI95 = pairedPolicyCE(blocks[i], blocks[0])
		if strata != nil {
			tmp := make([]policyBlock, o.ValidationRoots)
			for g := range policyStrataCount {
				for r, row := range strata[i] {
					tmp[r][0] = row[g]
				}
				if q := summarizePolicy(tmp, 0); q != nil {
					arm.Strata = append(arm.Strata, PolicyStratumQuality{2 + g/4, g % 4, *q})
				}
			}
		}
		log.Printf("Policy tuning %s: held-out CE %.6f (%d decisions), Δ from baseline %+.6f", arm.Name,
			arm.Overall.PolicyCE, arm.Overall.Decisions, arm.DeltaCE)
		if arm.Overall.PolicyCE < arms[best].Overall.PolicyCE {
			best = i
		}
	}
	return best, nil
}

func pairedPolicyCE(a, b []policyBlock) (float64, [2]float64) {
	var diff, squares float64
	var rows int
	for i := range a {
		diff += a[i][0].ce - b[i][0].ce
		rows += a[i][0].n
	}
	d := diff / float64(rows)
	for i := range a {
		x := a[i][0].ce - b[i][0].ce - d*float64(a[i][0].n)
		squares += x * x
	}
	n := float64(len(a))
	half := 1.96 * math.Sqrt(squares*n/(n-1)) / float64(rows)
	return d, [2]float64{d - half, d + half}
}
