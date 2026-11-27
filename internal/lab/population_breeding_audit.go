package lab

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"slices"

	"pokerlab/internal/cfr"
	"pokerlab/internal/ledger"
	"pokerlab/internal/neural"
	"pokerlab/internal/poker"
	"pokerlab/internal/wire"
)

type PopulationBreedingOptions struct {
	PolicyScaleOptions
	RegretRoots   int `json:"regret_roots_per_child"`
	StrategyRoots int `json:"strategy_roots_per_child"`
	SelectBlocks  int `json:"selection_seed_blocks"`
}

type BreedingArm struct {
	Slots    []string              `json:"frozen_3_plus_2_slots"`
	Newborns []*PopulationMember   `json:"newborns"`
	Dev      []BreedingDevelopment `json:"selection"`
	Winner   string                `json:"selected_before_holdout"`
}

type BreedingDevelopment struct {
	Member string      `json:"member"`
	Scores []cfr.Score `json:"scores_vs_frozen_elite"`
}

type PopulationBreedingReport struct {
	Protocol        string                    `json:"protocol"`
	Options         PopulationBreedingOptions `json:"options"`
	SourceRun       string                    `json:"source_run"`
	Directory       string                    `json:"artifact_directory"`
	Device          string                    `json:"device"`
	OpponentPool    []FrozenTeacher           `json:"frozen_training_policies"`
	Parents         []FrozenTeacher           `json:"shared_parents"`
	Independent     []LearnedOpponent         `json:"independent_opponents,omitempty"`
	OptimizerBatch  int                       `json:"optimizer_minibatch"`
	PolicySteps     int                       `json:"policy_steps_per_child"`
	AdvantageSteps  int                       `json:"advantage_steps_per_child"`
	CrossoverBlock  int                       `json:"crossover_block"`
	Control         BreedingArm               `json:"without_new_hybrids"`
	Hybrid          BreedingArm               `json:"with_hybrids"`
	DistillResults  []cfr.Score               `json:"distillation_vs_single_parent"`
	CrossResults    []cfr.Score               `json:"crossover_vs_warm_start"`
	SelectedResults []cfr.Score               `json:"selected_hybrid_pool_vs_selected_control_pool"`
}

// Start from the published five slots, with the same three survivors in
// both arms. Replace only the two newly born slots, not the parents, the
// off-focal opponents, the sealed seeds or the optimizer budgets.
func AuditPopulationBreeding(ctx context.Context, o PopulationBreedingOptions) (PopulationBreedingReport, error) {
	var out PopulationBreedingReport
	if o.Directory == "" || o.Python == "" || o.Blocks < 2 || o.Blocks > 8192 || o.Workers < 1 || o.Workers > 512 ||
		o.SelectBlocks < 2 || o.SelectBlocks > 8192 || o.RegretRoots < 1 || o.RegretRoots > 32768 ||
		o.StrategyRoots < 1 || o.StrategyRoots > 32768 || len(o.Opponents) != 0 && len(o.Opponents) != 2 {
		return out, fmt.Errorf("invalid population breeding audit budget")
	}
	source, err := readPolicyAuditManifest(o.Manifest)
	if err != nil {
		return out, err
	}
	opt, history := source.Options, source.Status.History
	if o.Generation == 0 {
		o.Generation = len(history)
	}
	if opt.PopulationSize != 5 || opt.ArtifactBucket == "" || o.Generation < 1 || o.Generation > len(history) {
		return out, fmt.Errorf("breeding audit needs a published five-agent MinIO population")
	}
	if err := checkPopulationAuditHistory(ctx, source, o.Generation); err != nil {
		return out, err
	}
	pool := make([]*PopulationMember, opt.PopulationSize)
	for i := range pool {
		pool[i] = &PopulationMember{ID: memberID(0, fmt.Sprintf("founder-%02d", i))}
	}
	for _, g := range history[:o.Generation] {
		pool, _, err = g.Population.resolve(pool)
		if err != nil {
			return out, err
		}
	}
	p := history[o.Generation-1].Population
	if len(p.Survivors) != 2 || !slices.Equal(p.Next[1:3], p.Survivors) {
		return out, fmt.Errorf("selected generation has no elite + two survivors to compare")
	}
	models := populationPolicies(pool)
	objects, err := verifyBenchModels(ctx, source, models)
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
	dir, err := os.MkdirTemp(base, "population-breeding-")
	if err != nil {
		return out, err
	}
	it := o.Generation + 1
	_, layers := opt.policyShape()
	out = PopulationBreedingReport{Protocol: "frozen-five-breeding-ab-v1", Options: o, SourceRun: source.Status.Run,
		Directory: dir, OptimizerBatch: opt.TrainBatch, PolicySteps: opt.policyStepBudget(), AdvantageSteps: opt.Steps,
		CrossoverBlock: (it - 1) % layers}
	var roster []*wire.Model
	for i, m := range models {
		out.OpponentPool = append(out.OpponentPool, FrozenTeacher{m.Id, 1})
		if i < 3 {
			out.Parents = append(out.Parents, FrozenTeacher{m.Id, 1})
		}
		local, err := stagePolicyModel(ctx, dir, fmt.Sprintf("input-%d", i), m, objects)
		if err != nil {
			return out, err
		}
		roster = append(roster, local)
	}
	for i := range rivals {
		x := &rivals[i]
		out.Independent = append(out.Independent, x.LearnedOpponent)
		x.model, err = stagePolicyModel(ctx, dir, fmt.Sprintf("opponent-%d", i), x.model, x.objects)
		if err != nil {
			return out, err
		}
	}
	if err := writeJSON(filepath.Join(dir, "plan.json"), out); err != nil {
		return out, err
	}
	hub := neural.NewHub()
	device, stop, err := startAuditWorker(ctx, hub, o.Python, o.Device, 13+len(rivals))
	if err != nil {
		return out, err
	}
	defer stop()
	out.Device = device
	// Local, temporary audit fits have the same training recipe but don't
	// publish to MinIO or use the remote optimizer snapshot transport.
	opt.Roots, opt.StrategyRoots = o.RegretRoots, o.StrategyRoots
	opt.PopulationValues, opt.OptimizerEvery, opt.Traverser = false, 0, "inline"
	opt.Seed = poker.Seed(o.Seed, 864)
	b := neural.NewBatcher(ctx, opt.batcherConfig(), hub.Infer)
	defer b.Close()
	r := &run{options: opt, rules: source.Rules, dir: dir, hub: hub, batcher: b, monitor: NewMonitor("breeding-audit", it, b)}
	r.budget.Limit = 768 << 20
	var teachers []teacherPlan
	for _, m := range roster[:3] {
		teachers = append(teachers, teacherPlan{m, 1})
	}
	parents := p.Next[:3]
	crossData := &PopulationMember{ID: "shared-cross-replay"}
	shared, rows, err := r.populationData(ctx, it, crossData, crossData.ID, "strategy", opt.StrategyRoots,
		r.populationPlan(it, 21, 855, nil, roster, teachers))
	if err != nil {
		return out, err
	}
	for i, arm := range []*BreedingArm{&out.Control, &out.Hybrid} {
		prefix := [2]string{"ordinary", "hybrid"}[i]
		first := &PopulationMember{ID: prefix + "-distill-slot", Origin: prefix, Parents: slices.Clone(parents)}
		second := &PopulationMember{ID: prefix + "-crossover-slot", Origin: prefix, Parents: slices.Clone(parents)}
		distill := teachers
		if i == 0 {
			first.Parents = []string{parents[0]}
			distill = teachers[:1] // imitate just the frozen incumbent
		}
		if err := r.populationPolicy(ctx, it, 20, first, roster, distill); err != nil {
			return out, err
		}
		init := &wire.PolicyInit{Base: roster[1]}
		if i == 1 {
			init.Donor, init.Block = roster[2], int32(out.CrossoverBlock)
		}
		second.Strategy, second.StrategyRows, second.Stages = shared, rows, slices.Clone(crossData.Stages)
		second.Policy, err = r.fitPopulation(ctx, it, second.ID+"-policy", "policy", "", shared, init,
			poker.Seed(opt.Seed, 856, uint64(it), 21), rows)
		if err != nil {
			return out, err
		}
		// Both arms pay for their own bootstraps, including in cases where
		// one child ultimately fails the validation arena.
		for j, child := range []*PopulationMember{first, second} {
			if err := r.collectPopulationRegrets(ctx, it, child, child, 20+j, roster); err != nil {
				return out, err
			}
			if err := r.populationAdvantage(ctx, it, 20+j, child); err != nil {
				return out, err
			}
		}
		arm.Newborns = []*PopulationMember{first, second}
		arm.Slots = append(slices.Clone(parents), first.ID, second.ID)
	}
	lineups := cfr.Baselines()
	if len(rivals) != 0 {
		for _, l := range learnedLineups(b, rivals) {
			lineups = append(lineups, l.Lineup)
		}
	}
	all := make(map[string]*wire.Model)
	for i, id := range parents {
		all[id] = roster[i]
	}
	for _, arm := range []*BreedingArm{&out.Control, &out.Hybrid} {
		for _, m := range arm.Newborns {
			all[m.ID] = m.Policy.Model
		}
	}
	play := func(label, id, control string, domain uint64, blocks int) ([]cfr.Score, error) {
		var scores []cfr.Score
		for i, l := range lineups {
			s, err := cfr.Evaluate(ctx, source.Rules, poker.Seed(o.Seed, domain, uint64(i)), blocks, o.Workers,
				&cfr.Counters{}, cfr.Network(b, all[id]), cfr.Network(b, all[control]), l)
			if err != nil {
				return nil, err
			}
			scores = append(scores, s)
		}
		log.Printf("breeding %s %s / %s: %+.2f pp", label, id, control, populationArenaMean(scores))
		return scores, nil
	}
	measured := make(map[string][]cfr.Score)
	for _, arm := range []*BreedingArm{&out.Control, &out.Hybrid} {
		for _, id := range arm.Slots {
			if measured[id] == nil {
				measured[id], err = play("selection", id, parents[0], 862, o.SelectBlocks)
				if err != nil {
					return out, err
				}
			}
			arm.Dev = append(arm.Dev, BreedingDevelopment{id, measured[id]})
		}
		arm.Winner = chooseBreedingWinner(parents[0], arm.Dev)
	}
	if err := writeJSON(filepath.Join(dir, "selection.json"), out); err != nil {
		return out, err
	}
	for i, dst := range []*[]cfr.Score{&out.DistillResults, &out.CrossResults} {
		*dst, err = play("newborn-holdout", out.Hybrid.Newborns[i].ID, out.Control.Newborns[i].ID, 863, o.Blocks)
		if err != nil {
			return out, err
		}
	}
	out.SelectedResults, err = play("selected-holdout", out.Hybrid.Winner, out.Control.Winner, 863, o.Blocks)
	if err != nil {
		return out, err
	}
	return out, writeJSON(filepath.Join(dir, "report.json"), out)
}

func chooseBreedingWinner(incumbent string, scores []BreedingDevelopment) string {
	var candidates []*PopulationCandidate
	for _, v := range scores {
		if v.Member == incumbent || populationPromote(v.Scores) {
			candidates = append(candidates, &PopulationCandidate{Member: &PopulationMember{ID: v.Member}, Results: v.Scores})
		}
	}
	if len(candidates) == 0 {
		return incumbent
	}
	return rankPopulation(candidates)[0].Member.ID
}

func checkPopulationAuditHistory(ctx context.Context, source manifest, generation int) error {
	dsn := os.Getenv("POKERLAB_POSTGRES_DSN")
	if dsn == "" {
		return fmt.Errorf("breeding audit requires committed PostgreSQL population history")
	}
	store, err := ledger.Open(ctx, dsn)
	if err != nil {
		return err
	}
	defer store.Close()
	if err := store.Own(ctx, source.Status.Run); err != nil {
		return err
	}
	run, err := store.Load(ctx)
	if err != nil {
		return err
	}
	records, err := store.Generations(ctx)
	if err != nil {
		return err
	}
	if run.State != "complete" || run.Iteration != len(records) || len(records) != len(source.Status.History) || generation > len(records) {
		return fmt.Errorf("population has no complete committed history")
	}
	var rules poker.Rules
	var opts Options
	if err := json.Unmarshal(run.Rules, &rules); err != nil {
		return err
	}
	if err := json.Unmarshal(run.Options, &opts); err != nil {
		return err
	}
	a, b := opts, source.Options
	for _, o := range []*Options{&a, &b} {
		o.HTTP, o.GRPC, o.Python, o.Traverser, o.Resume = "", "", "", "", ""
		o.WorkerTLS, o.Stay, o.OverridePython, o.OverrideTraverser = Options{}.WorkerTLS, false, false, false
		o.LocalWorkerResident = 0
	}
	if !equalAuditJSON(rules, source.Rules) || !equalAuditJSON(a, b) {
		return fmt.Errorf("population manifest disagrees with the committed training recipe or rules")
	}
	for i, raw := range records[:generation] {
		var g Generation
		if err := json.Unmarshal(raw, &g); err != nil {
			return err
		}
		if g.Iteration != i+1 || !equalAuditJSON(g.Population, source.Status.History[i].Population) {
			return fmt.Errorf("population manifest differs from committed generation %d", i+1)
		}
	}
	return nil
}

func equalAuditJSON(a, b any) bool {
	p, e1 := json.Marshal(a)
	q, e2 := json.Marshal(b)
	return e1 == nil && e2 == nil && slices.Equal(p, q)
}
