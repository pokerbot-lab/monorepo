package lab

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"path/filepath"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
	"pokerlab/internal/ledger"
	"pokerlab/internal/neural"
	"pokerlab/internal/wire"
)

type PopulationLabelBranchOptions struct {
	PolicyScaleOptions
	RetestReport string `json:"gate_retest_report"`
}

type PopulationLabelBranchCase struct {
	Member       string                `json:"member"`
	Generation   int                   `json:"generation"`
	OldTeacher   string                `json:"old_teacher"`
	NewTeacher   string                `json:"new_teacher"`
	Original     string                `json:"original_policy"`
	Elite        string                `json:"then_elite"`
	Rows         int64                 `json:"rows"`
	Seed         uint64                `json:"optimizer_seed"`
	OrderedObs   string                `json:"ordered_observations_sha256,omitempty"`
	OriginalData []ScaleShard          `json:"original_strategy,omitempty"`
	NewData      []ScaleShard          `json:"relabeled_strategy,omitempty"`
	Targets      PolicyTransferTargets `json:"relabeling"`
	Policy       *wire.Trained         `json:"relabeled_policy,omitempty"`
	VsOriginal   []cfr.Score           `json:"vs_original_policy,omitempty"`
	VsElite      []cfr.Score           `json:"vs_then_elite,omitempty"`
}

type PopulationLabelBranchReport struct {
	Protocol    string                       `json:"protocol"`
	SourceRun   string                       `json:"source_run"`
	Directory   string                       `json:"artifact_directory"`
	Options     PopulationLabelBranchOptions `json:"options"`
	Device      string                       `json:"device,omitempty"`
	PolicyShape PolicyArchitecture           `json:"policy_architecture"`
	Steps       int                          `json:"policy_steps"`
	Batch       int                          `json:"optimizer_minibatch"`
	Cases       []PopulationLabelBranchCase  `json:"cases"`
}

// AuditPopulationLabelBranch asks whether rejected teachers that passed
// the larger dev retest would actually help their own Policy, holding
// the recorded behavior observations, recipe, seed and arena roster fixed.
func AuditPopulationLabelBranch(ctx context.Context, o PopulationLabelBranchOptions) (PopulationLabelBranchReport, error) {
	var out PopulationLabelBranchReport
	if o.Manifest == "" || o.RetestReport == "" || o.Directory == "" || o.Python == "" || o.Generation != 0 ||
		o.Workers < 1 || o.Workers > 512 || o.Blocks < 1024 || o.Blocks > 8192 || len(o.Opponents) != 0 {
		return out, fmt.Errorf("invalid population label branch settings")
	}
	source, _, objects, err := loadStoppedPopulation(ctx, o.Manifest)
	if err != nil {
		return out, err
	}
	raw, err := os.ReadFile(o.RetestReport)
	if err != nil {
		return out, err
	}
	var retest PopulationGateRetestReport
	if err := json.Unmarshal(raw, &retest); err != nil {
		return out, err
	}
	if retest.Protocol != "frozen-rejected-population-gates-v1" || retest.Source != source.Status.Run ||
		retest.Options.Seed == o.Seed || retest.PerKind < 1 || retest.PerKind > 5 || !source.Options.PopulationSoloTeacher {
		return out, fmt.Errorf("label branch requires a compatible larger dev retest and a new seed")
	}
	history, opt := source.Status.History, source.Options
	planned, err := planPopulationGateTrials(history, opt.PopulationSize, retest.PerKind)
	if err != nil || len(planned) == 0 || len(planned) != len(retest.Trials) {
		return out, fmt.Errorf("retest trials do not match the archived dev selection")
	}
	var selected []PopulationGateTrial
	for i, plan := range planned {
		result := retest.Trials[i]
		if !equalAuditJSON(plan.Original, result.Original) || plan.Kind != result.Kind || plan.Member != result.Member ||
			plan.Generation != result.Generation || plan.Candidate.GetId() != result.Candidate.GetId() ||
			plan.Control.GetId() != result.Control.GetId() || len(result.Retest) != len(plan.Original) ||
			result.Passed != populationPromote(result.Retest) {
			return out, fmt.Errorf("inconsistent retest trial %d", i)
		}
		for n, s := range result.Retest {
			if s.Lineup != plan.Original[n].Lineup || s.Seeds != retest.Options.Blocks || s.IntervalPct == nil {
				return out, fmt.Errorf("retest trial %d has incomplete dev scores", i)
			}
		}
		if result.Kind == "teacher" && result.Passed {
			selected = append(selected, plan)
		}
	}
	if len(selected) == 0 {
		return out, fmt.Errorf("no rejected teacher passed the larger retest")
	}
	dsn := os.Getenv("POKERLAB_POSTGRES_DSN")
	s, err := ledger.Open(ctx, dsn)
	if err != nil {
		return out, err
	}
	defer s.Close()
	if err := s.Own(ctx, source.Status.Run); err != nil {
		return out, err
	}
	artifacts, err := s.Artifacts(ctx)
	if err != nil {
		return out, err
	}
	byName := make(map[string]ledger.Artifact, len(artifacts))
	for _, a := range artifacts {
		byName[a.Name] = a
	}
	base, err := filepath.Abs(o.Directory)
	if err != nil {
		return out, err
	}
	if err := os.MkdirAll(base, 0755); err != nil {
		return out, err
	}
	dir, err := os.MkdirTemp(base, "population-label-branch-")
	if err != nil {
		return out, err
	}
	w, layers := opt.policyShape()
	out = PopulationLabelBranchReport{Protocol: "fixed-population-observation-label-branch-v1", SourceRun: source.Status.Run,
		Directory: dir, Options: o, PolicyShape: policyArchitecture(w, layers), Steps: opt.policyStepBudget(), Batch: opt.TrainBatch}
	type inputs struct {
		original *PopulationMember
		elite    *wire.Model
		roster   []*wire.Model
	}
	var work []inputs
	for _, t := range selected {
		g := history[t.Generation-1]
		job := inputs{elite: history[t.Generation-2].Policy.GetModel()}
		for slot, c := range g.Population.Candidates {
			m := c.Member
			job.roster = append(job.roster, m.Policy.Model)
			if m.ID == t.Member {
				job.original = m
				out.Cases = append(out.Cases, PopulationLabelBranchCase{Member: m.ID, Generation: t.Generation,
					OldTeacher: t.Control.GetId(), NewTeacher: t.Candidate.GetId(), Original: m.Policy.Model.Id, Elite: job.elite.Id,
					Rows: int64(m.StrategyRows), Seed: poker.Seed(opt.Seed, 853, uint64(t.Generation), uint64(slot))})
			}
		}
		if job.original == nil || job.original.LabelTeacher.GetId() != t.Control.GetId() || job.original.Advantage.Model.Id != t.Candidate.GetId() {
			return out, fmt.Errorf("label branch would replace the wrong teacher")
		}
		work = append(work, job)
	}
	if err := writeJSON(filepath.Join(dir, "plan.json"), out); err != nil {
		return out, err
	}
	local := make(map[string]*wire.Model)
	stage := func(m *wire.Model) (*wire.Model, error) {
		if x := local[m.Id]; x != nil {
			return x, nil
		}
		if err := objects.RegisterCheckpoint(ctx, m.Path, m.Id); err != nil {
			return nil, err
		}
		result, err := stagePolicyModel(ctx, dir, m.Head+"-"+m.Id, m, objects)
		if err == nil {
			local[m.Id] = result
		}
		return result, err
	}
	hub := neural.NewHub()
	out.Device, err = runPopulationLabelBranch(ctx, source.Rules, opt, &out, hub, func(i int) (populationLabelData, error) {
		x := work[i]
		a := &out.Cases[i]
		caseDir := filepath.Join(dir, a.Member)
		if err := os.MkdirAll(caseDir, 0700); err != nil {
			return populationLabelData{}, err
		}
		var receipts []ledger.Artifact
		for _, ref := range x.original.Strategy {
			r := byName[objects.Name(ref)]
			if r.Digest == "" {
				return populationLabelData{}, fmt.Errorf("missing committed Strategy shard")
			}
			receipts = append(receipts, r)
		}
		paths, staged, err := stagePolicyShards(ctx, caseDir, x.original.Strategy, receipts, objects)
		a.OriginalData = staged
		if err != nil {
			return populationLabelData{}, err
		}
		var models []*wire.Model
		for _, m := range append([]*wire.Model{x.original.Advantage.Model, x.original.Policy.Model, x.elite}, x.roster...) {
			local, err := stage(m)
			if err != nil {
				return populationLabelData{}, err
			}
			models = append(models, local)
		}
		return populationLabelData{paths: paths, teacher: models[0], original: models[1], elite: models[2], roster: models[3:]}, nil
	})
	if err != nil {
		return out, err
	}
	return out, writeJSON(filepath.Join(dir, "report.json"), out)
}

type populationLabelData struct {
	paths                    []string
	teacher, original, elite *wire.Model
	roster                   []*wire.Model
}

func runPopulationLabelBranch(ctx context.Context, rules poker.Rules, opt Options, out *PopulationLabelBranchReport,
	hub *neural.Hub, inputs func(int) (populationLabelData, error),
) (string, error) {
	o := out.Options
	device, stop, err := startAuditWorker(ctx, hub, o.Python, o.Device, 12)
	if err != nil {
		return "", err
	}
	defer stop()
	b := neural.NewBatcher(ctx, auditBatchConfig(), hub.Infer)
	defer b.Close()
	for i := range out.Cases {
		a := &out.Cases[i]
		x, err := inputs(i)
		if err != nil {
			return device, err
		}
		dir := filepath.Join(out.Directory, a.Member, "relabel")
		if err := os.Mkdir(dir, 0700); err != nil {
			return device, err
		}
		sum, n, err := transferObservationDigest(ctx, x.paths)
		if err != nil || n != a.Rows {
			return device, fmt.Errorf("could not verify archived observations: %v", err)
		}
		a.OrderedObs = sum
		fit := func(name string, data []string) (*wire.Trained, error) {
			return verifiedLocalFit(ctx, hub, &wire.Training{Head: "policy", Output: filepath.Join(dir, name+".pt"),
				Shards: data, Seed: a.Seed, Steps: int32(out.Steps), BatchSize: int32(out.Batch),
				ReservoirSize: int32(opt.Reservoir), Width: int32(out.PolicyShape.Width), Blocks: int32(out.PolicyShape.Layers),
				PolicyLearningRate: opt.PolicyLearningRate}, a.Rows)
		}
		check, err := fit("control", x.paths)
		if err != nil {
			return device, err
		}
		if check.GetModel().GetId() != x.original.GetId() {
			return device, fmt.Errorf("baseline did not reproduce %s's committed Policy", a.Member)
		}
		newPaths, files, receipt, err := relabelTransferReplay(ctx, dir, x.paths, x.teacher, hub.Infer)
		if err != nil {
			return device, err
		}
		a.NewData, a.Targets = files, receipt
		sum, n, err = transferObservationDigest(ctx, newPaths)
		if err != nil || n != a.Rows || sum != a.OrderedObs {
			return device, fmt.Errorf("label branch changed observations: %v", err)
		}
		a.Policy, err = fit("candidate", newPaths)
		if err != nil {
			return device, err
		}
		cfg := o.PolicyScaleOptions
		cfg.Seed = poker.Seed(o.Seed, 880, uint64(i))
		lineups := append(cfr.Baselines(), populationLineup(&run{batcher: b}, x.roster))
		a.VsOriginal, err = evaluateFrozenPair(ctx, rules, cfg, b, lineups, a.Policy.Model, x.original, 880, o.Blocks)
		if err != nil {
			return device, err
		}
		a.VsElite, err = evaluateFrozenPair(ctx, rules, cfg, b, lineups, a.Policy.Model, x.elite, 880, o.Blocks)
		if err != nil {
			return device, err
		}
		log.Printf("population label branch %s: %+.2f pp vs own Policy, %+.2f vs elite",
			a.Member, populationArenaMean(a.VsOriginal), populationArenaMean(a.VsElite))
		if err := writeJSON(filepath.Join(out.Directory, a.Member, "report.json"), a); err != nil {
			return device, err
		}
	}
	return device, nil
}
