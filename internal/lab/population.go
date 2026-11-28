package lab

import (
	"context"
	"fmt"
	"log"
	"path/filepath"
	"slices"
	"strings"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/poker"
	"pokerlab/internal/wire"
)

const populationMethod = "frozen-population-v1"

type PopulationReplay struct {
	Generation int      `json:"generation"`
	Rows       uint64   `json:"rows"`
	Shards     []string `json:"shards"`
}

type PopulationMember struct {
	ID           string             `json:"id"`
	Lineage      string             `json:"lineage,omitempty"`
	Parents      []string           `json:"parents,omitempty"`
	Origin       string             `json:"origin"`
	Policy       *wire.Trained      `json:"policy"`
	Advantage    *wire.Trained      `json:"advantage"`
	LabelTeacher *wire.Model        `json:"active_label_teacher,omitempty"`
	Value        *ValueReport       `json:"shadow_value,omitempty"`
	Replay       []PopulationReplay `json:"regret_replay"`
	Strategy     []string           `json:"strategy_shards"`
	StrategyRows uint64             `json:"strategy_rows"`
	Stages       []DatasetStage     `json:"dataset_stages"`
}

type PopulationCandidate struct {
	Member          *PopulationMember `json:"member"`
	TableDraws      [][3]int          `json:"ordered_opponent_slots_and_root_count"`
	Teachers        []FrozenTeacher   `json:"policy_teachers"`
	Behavior        []FrozenTeacher   `json:"strategy_behavior_teachers,omitempty"`
	TeacherVsParent []cfr.Score       `json:"new_teacher_vs_active_parent,omitempty"`
	Results         []cfr.Score       `json:"selection_scores"`
}

type PopulationBirth struct {
	Member    *PopulationMember `json:"member"`
	Control   *wire.Trained     `json:"crossover_control,omitempty"`
	Block     *int              `json:"crossover_block,omitempty"`
	Results   []cfr.Score       `json:"scores_vs_elite"`
	Crossover []cfr.Score       `json:"scores_vs_unmodified_parent,omitempty"`
	Accepted  bool              `json:"accepted"`
}

type PopulationReport struct {
	MatchedArena    *MatchedArenaReport    `json:"matched_arena,omitempty"`
	Monitoring      []ModelObservation     `json:"monitoring,omitempty"`
	RegretInference *neural.Workload       `json:"joint_regret_inference,omitempty"`
	RegretSeconds   float64                `json:"joint_regret_seconds,omitempty"`
	Input           []string               `json:"input_slots"`
	FixedCohort     bool                   `json:"fixed_cohort,omitempty"`
	EliteIn         string                 `json:"previous_elite,omitempty"`
	Candidates      []*PopulationCandidate `json:"candidates"`
	Survivors       []string               `json:"current_survivors"`
	Births          []PopulationBirth      `json:"births,omitempty"`
	Next            []string               `json:"next_slots"`
	Champion        string                 `json:"champion"`
}

const terminalReplayWindow = 2

func (o Options) guardedFullRegret() bool {
	return o.FullRegretMaxHands != 0 || o.FullRegretMaxActions != 0
}

func (o Options) boundedRegretReplay() bool { return o.guardedFullRegret() || o.jointHandRegret() }

func (o Options) jointHandRegret() bool { return o.HandChipRegret || o.MatchedHandLeaf != "" }

// CLI defaults apply only to new runs. Persisted options on resume always
// describe the original mode, including unguarded v10 full-tree experiments.
func (o *Options) ApplyNewFixedCohortDefaults(explicit map[string]bool) {
	if o.MatchedHandLeaf != "" {
		o.applyMatchedHandDefaults(explicit)
		return
	}
	if !o.PopulationFixedLines {
		return
	}
	if !explicit["full-tournament-regret"] && !explicit["hand-chip-regret"] {
		o.HandChipRegret = true
	}
	if !o.FullTournamentRegret && !o.HandChipRegret {
		return
	}
	if o.FullTournamentRegret {
		if !explicit["full-regret-max-hands"] {
			o.FullRegretMaxHands = cfr.DefaultFullRegretMaxHands
		}
		if !explicit["full-regret-max-actions"] {
			o.FullRegretMaxActions = cfr.DefaultFullRegretMaxActions
		}
	}
	if o.HandChipRegret {
		if !explicit["roots"] && o.PopulationSize > 0 {
			o.Roots = (10240 + o.PopulationSize - 1) / o.PopulationSize
		}
		if !explicit["exact-blind-clock"] {
			o.ExactBlindClock = true
		}
		if !explicit["population-late-coverage"] && o.Roots >= 16 {
			o.PopulationLateCoverage = true
		}
		if !explicit["population-average-policy"] {
			o.PopulationAveragePolicy = true
		}
	}
	if !explicit["traverse-root-workers"] {
		o.TraverseRootWorkers = 4
	}
	if !explicit["population-replay"] {
		o.PopulationReplay = terminalReplayWindow
	}
	o.ExpireRegretPayloads = o.boundedRegretReplay() && !o.ArchiveExpiredRegret
}

func (o Options) validatePopulation() error {
	if err := o.validateMatchedHand(); err != nil {
		return err
	}
	if o.HandChipRegret && (!o.PopulationFixedLines || o.FullTournamentRegret || o.guardedFullRegret() ||
		o.CommonRolloutRNG || o.PopulationReplay != terminalReplayWindow || o.DatasetMiB <= 0) {
		return fmt.Errorf("hand Chip EV requires fixed lines, two replay generations and a positive dataset budget, without tournament continuations")
	}
	if (o.PopulationLateCoverage || o.PopulationAveragePolicy) && !o.PopulationFixedLines {
		return fmt.Errorf("late coverage and own-lineage averaging require --population-fixed-lines")
	}
	if o.PopulationLateCoverage && o.Roots < 16 {
		return fmt.Errorf("late coverage requires at least 16 regret roots per line")
	}
	if o.ExactBlindClock && !o.PopulationFixedLines {
		return fmt.Errorf("--exact-blind-clock is currently supported only with fixed population lines")
	}
	if o.StableAdvantageInference && !o.PopulationFixedLines {
		return fmt.Errorf("--stable-advantage-inference requires --population-fixed-lines")
	}
	if o.CommonRolloutRNG && !o.PopulationFixedLines {
		return fmt.Errorf("--common-rollout-rng requires --population-fixed-lines")
	}
	if o.FullTournamentRegret && (!o.PopulationFixedLines || o.PopulationLateCoverage ||
		o.CommonRolloutRNG || o.DatasetMiB <= 0) {
		return fmt.Errorf("--full-tournament-regret requires fixed lines and a positive dataset budget, without late coverage or common rollout RNG")
	}
	if o.guardedFullRegret() && (!o.FullTournamentRegret || o.PopulationReplay != terminalReplayWindow ||
		!(cfr.FullRegretLimits{Hands: o.FullRegretMaxHands, Actions: o.FullRegretMaxActions}).Valid()) {
		return fmt.Errorf("guarded full tournament regret requires both valid depth guards and --population-replay 2")
	}
	if o.ExpireRegretPayloads && (!o.boundedRegretReplay() || o.ArchiveExpiredRegret) {
		return fmt.Errorf("physical regret expiry requires a bounded replay recipe without archival")
	}
	if o.PopulationValueSteps < 0 || o.PopulationValueSteps > 1<<30 || o.PopulationValueSteps != 0 && !o.PopulationFixedLines {
		return fmt.Errorf("independent shadow Value steps require fixed population lines")
	}
	if o.PopulationSize == 0 {
		if o.PopulationValues || o.PopulationSoloTeacher || o.PopulationFixedLines {
			return fmt.Errorf("population options require --population-size")
		}
		return nil
	}
	if o.PopulationSize < 2 || o.PopulationSize > 5 || o.PopulationReplay < 1 || o.PopulationReplay > 32 ||
		o.Width > 512 || o.Blocks > 12 || o.Iterations > 64 || o.Roots > 65536 || o.StrategyRoots > 65536 ||
		o.Reservoir < o.TrainBatch || o.EvalSeeds < 2 || o.EvalSeeds > 8192 {
		return fmt.Errorf("invalid population size, replay window, model or training budget")
	}
	if o.LeagueSize != 0 || o.valueEnabled() || o.ProbeRoots != 0 || o.TeacherGateSeeds != 0 ||
		o.PolicyValidationRoots != 0 || o.CrossoverSeeds != 0 || o.TrainingOpponentShare != 0 ||
		o.RiverSeeds != 0 || o.RiverAuditRoots != 0 || o.FrozenPrefix != nil || o.AdvantageCurrentReplayCap != 0 {
		return fmt.Errorf("population mode replaces single-learner league/gates/crossover/probes and uses rollout only")
	}
	if o.PopulationValues && (o.ValueRoots < 1 || o.ValueRoots > 65536 || o.ValueValidationRoots < 2 || o.ValueValidationRoots > 8192) {
		return fmt.Errorf("invalid shadow Value budget")
	}
	if o.PopulationFixedLines && (o.PopulationSoloTeacher || !o.PopulationValues ||
		!o.boundedRegretReplay() && o.PopulationReplay < o.Iterations) {
		return fmt.Errorf("fixed population lines require shadow Value, no solo-teacher selection, and full replay in legacy mode")
	}
	return nil
}

func memberID(it int, slot string) string { return fmt.Sprintf("p%04d-%s", it, slot) }

func populationIDs(members []*PopulationMember) []string {
	out := make([]string, len(members))
	for i, m := range members {
		out[i] = m.ID
	}
	return out
}

func populationPolicies(members []*PopulationMember) []*wire.Model {
	models := make([]*wire.Model, len(members))
	for i, m := range members {
		models[i] = m.Policy.GetModel()
	}
	return models
}

func populationTrainingModel(m *PopulationMember) *wire.Model {
	if teacher := m.activeAdvantage(); teacher != nil {
		return teacher
	}
	return m.Policy.GetModel() // untrained founders use uniform; births bootstrap with their own Policy
}

func (m *PopulationMember) activeAdvantage() *wire.Model {
	if m.LabelTeacher != nil {
		return m.LabelTeacher
	}
	return m.Advantage.GetModel()
}

func populationTeacherPlan(parent, next *wire.Model) []teacherPlan {
	t := []teacherPlan{{model: next, weight: 1}}
	if parent != nil && parent.Id != next.Id {
		t = append([]teacherPlan{{model: parent, weight: 1}}, t...)
	}
	return t
}

func describePopulationTeachers(teachers []teacherPlan) []FrozenTeacher {
	out := make([]FrozenTeacher, 0, len(teachers))
	for _, t := range teachers {
		out = append(out, FrozenTeacher{t.model.GetId(), t.weight})
	}
	return out
}

func selectPopulationTeacher(parent, next *wire.Model, scores []cfr.Score) *wire.Model {
	if parent == nil || parent.GetId() == next.GetId() || populationPromote(scores) {
		return next
	}
	return parent
}

// Draw both seats independently with replacement from immutable snapshots.
// The draw RNG is distinct from the game seed and never enters observations.
func populationRoot(master, domain uint64, it, slot, index int, focal *wire.Model, roster []*wire.Model) (rootPlan, [2]int) {
	key := poker.Seed(master, domain, uint64(it), uint64(slot), uint64(index))
	rng := poker.RNG(poker.Seed(key, 1))
	seat := index % poker.Seats
	pair := [2]int{rng.IntN(len(roster)), rng.IntN(len(roster))}
	table := uniformTable(focal)
	for i, id := range pair {
		table[(seat+i+1)%poker.Seats] = roster[id]
	}
	return rootPlan{poker.Seed(key, 2), seat, table}, pair
}

func populationDrawCounts(master uint64, it, slot, roots int, roster []*wire.Model) [][3]int {
	size := len(roster)
	draws := make([][3]int, size*size)
	for j := range draws {
		draws[j] = [3]int{j / size, j % size, 0}
	}
	for root := 0; root < roots; root++ {
		_, pair := populationRoot(master, 850, it, slot, root, nil, roster)
		draws[pair[0]*size+pair[1]][2]++
	}
	return draws
}

func (r *run) populationPlan(it, slot int, domain uint64, model *wire.Model, roster []*wire.Model, teachers []teacherPlan) datasetPlan {
	return datasetPlan{teachers: teachers, root: func(i int) rootPlan {
		root, _ := populationRoot(r.options.Seed, domain, it, slot, i, model, roster)
		return root
	}}
}

func (r *run) populationData(ctx context.Context, it int, m *PopulationMember, scope, kind string, roots int, plan datasetPlan) ([]string, uint64, error) {
	r.datasetStages = nil
	paths, err := r.scopedShards(ctx, it, scope, scope+"-"+kind, kind, roots, plan)
	if err != nil {
		return nil, 0, err
	}
	p := r.datasetStages[0]
	m.Stages = append(m.Stages, p)
	return paths, p.Examples, nil
}

func (r *run) collectPopulationRegrets(ctx context.Context, it int, m, parent *PopulationMember, slot int, roster []*wire.Model) error {
	plan := r.populationPlan(it, slot, 850, populationTrainingModel(parent), roster, nil)
	plan.fullTournamentRegret = r.options.FullTournamentRegret
	plan.fullRegretLimits = cfr.FullRegretLimits{Hands: r.options.FullRegretMaxHands, Actions: r.options.FullRegretMaxActions}
	plan.wideRegretHands = r.options.PopulationFixedLines && !plan.fullTournamentRegret
	plan.lateRegretCoverage = r.options.PopulationLateCoverage
	plan.commonRolloutRNG = r.options.CommonRolloutRNG
	paths, rows, err := r.populationData(ctx, it, m, m.ID, "regret", r.options.Roots, plan)
	if err == nil {
		m.Replay = append(slices.Clone(parent.Replay), PopulationReplay{it, rows, paths})
		m.Replay = m.Replay[max(0, len(m.Replay)-r.options.PopulationReplay):]
	}
	return err
}

func (r *run) fitPopulation(ctx context.Context, it int, label, head, profile string, paths []string,
	init *wire.PolicyInit, seed uint64, rows uint64,
) (*wire.Trained, error) {
	if rows < uint64(r.options.TrainBatch) {
		return nil, fmt.Errorf("%s: %d examples cannot fill the fixed AdamW minibatch %d", label, rows, r.options.TrainBatch)
	}
	t, err := r.fitSeed(ctx, it, label, head, profile, paths, init, seed)
	if err != nil {
		return nil, err
	}
	if t.GetSeen() != int64(rows) || t.GetExamples() != int64(min(rows, uint64(r.options.Reservoir))) ||
		t.GetPolicyInitialized() != (init != nil) {
		return nil, fmt.Errorf("%s training receipt does not match its frozen input and initialization", label)
	}
	return t, nil
}

func (r *run) populationAdvantage(ctx context.Context, it, slot int, m *PopulationMember) error {
	var shards []string
	var rows uint64
	for _, span := range m.Replay {
		shards = append(shards, span.Shards...)
		rows += span.Rows
	}
	var err error
	m.Advantage, err = r.fitPopulation(ctx, it, m.ID+"-advantage", "advantage", "", shards, nil,
		poker.Seed(r.options.Seed, 851, uint64(it), uint64(slot)), rows)
	return err
}

func (r *run) populationPolicy(ctx context.Context, it, slot int, m *PopulationMember,
	roster []*wire.Model, teachers []teacherPlan,
) error {
	var err error
	plan := r.populationPlan(it, slot, 852, nil, roster, teachers)
	if len(teachers) > 1 {
		plan.strategyLabel = m.LabelTeacher
	}
	m.Strategy, m.StrategyRows, err = r.populationData(ctx, it, m, m.ID, "strategy", r.options.StrategyRoots, plan)
	if err != nil {
		return err
	}
	m.Policy, err = r.fitPopulation(ctx, it, m.ID+"-policy", "policy", "", m.Strategy, nil,
		poker.Seed(r.options.Seed, 853, uint64(it), uint64(slot)), m.StrategyRows)
	return err
}

func (r *run) executePopulation(ctx context.Context) error {
	o := r.options
	if o.PopulationFixedLines {
		return r.executeFixedCohort(ctx)
	}
	pool := make([]*PopulationMember, o.PopulationSize)
	var champion *PopulationMember
	var archive []PopulationArchiveEntry
	for i := range pool {
		pool[i] = &PopulationMember{ID: memberID(0, fmt.Sprintf("founder-%02d", i)), Origin: "uniform"}
	}
	for _, g := range r.history {
		var err error
		pool, champion, err = g.Population.resolve(pool)
		if err != nil {
			return err
		}
		archive = advancePopulationArchive(archive, g.Iteration, g.Population)
	}
	if len(r.history) > 0 {
		if err := r.writePopulationFiles(pool, champion, archive); err != nil {
			return err
		}
	}
	for it := len(r.history) + 1; it <= o.Iterations; it++ {
		p, err := r.populationRound(ctx, it, pool, champion)
		if err != nil {
			return fmt.Errorf("population generation %d: %w", it, err)
		}
		next, winner, err := p.resolve(pool)
		if err != nil {
			return err
		}
		g := Generation{Iteration: it, Continuation: "rollout", Population: p, Policy: winner.Policy, Advantage: winner.Advantage,
			RegretShards: winner.Replay[len(winner.Replay)-1].Shards, StrategyShards: winner.Strategy,
			Value: winner.Value, Promoted: champion == nil || winner.ID != champion.ID}
		for _, c := range p.Candidates {
			if c.Member.ID == winner.ID {
				g.Results, g.DatasetStages = c.Results, c.Member.Stages
			}
		}
		if err := r.publishGeneration(ctx, g); err != nil {
			return err
		}
		archive = advancePopulationArchive(archive, it, p)
		if err := r.writePopulationFiles(next, winner, archive); err != nil {
			return err
		}
		r.monitor.Add(g)
		if err := r.save(); err != nil {
			return err
		}
		pool, champion = next, winner
		log.Printf("population %d: %d active, champion %s (%.12s)", it, len(pool), winner.ID, winner.Policy.Model.Id)
	}
	return nil
}

func (r *run) populationRound(ctx context.Context, it int, pool []*PopulationMember, elite *PopulationMember) (*PopulationReport, error) {
	p := &PopulationReport{Input: populationIDs(pool)}
	if elite != nil {
		p.EliteIn = elite.ID
	}
	roster := populationPolicies(pool)
	// No new fit starts until all five regret corpora have been sealed.
	for i, parent := range pool {
		m := &PopulationMember{ID: memberID(it, fmt.Sprintf("learner-%02d", i)), Origin: "fit", Parents: []string{parent.ID}}
		if err := r.collectPopulationRegrets(ctx, it, m, parent, i, roster); err != nil {
			return nil, err
		}
		p.Candidates = append(p.Candidates, &PopulationCandidate{Member: m,
			TableDraws: populationDrawCounts(r.options.Seed, it, i, r.options.Roots, roster)})
	}
	for i, c := range p.Candidates {
		if err := r.populationAdvantage(ctx, it, i, c.Member); err != nil {
			return nil, err
		}
	}
	learned := make([]*PopulationMember, 0, len(pool))
	for i, c := range p.Candidates {
		m := c.Member
		previous, next := pool[i].activeAdvantage(), m.Advantage.Model
		teachers := populationTeacherPlan(previous, next)
		c.Teachers = describePopulationTeachers(teachers)
		if o := r.options; o.PopulationSoloTeacher {
			c.Behavior = c.Teachers
			if len(teachers) == 2 {
				var err error
				c.TeacherVsParent, err = r.populationArena(ctx, it, m.ID+"-solo-teacher", next, previous, roster)
				if err != nil {
					return nil, err
				}
			}
			m.LabelTeacher = selectPopulationTeacher(previous, next, c.TeacherVsParent)
			c.Teachers = []FrozenTeacher{{m.LabelTeacher.Id, 1}}
			log.Printf("%s solo teacher: %.12s (new %.12s)", m.ID, m.LabelTeacher.Id, next.Id)
		}
		if err := r.populationPolicy(ctx, it, i, m, roster, teachers); err != nil {
			return nil, err
		}
		if err := r.populationShadowValue(ctx, it, i, m, roster); err != nil {
			return nil, err
		}
		learned = append(learned, m)
	}
	return p, r.selectPopulation(ctx, it, p, pool, learned, elite)
}

func (p *PopulationReport) resolve(pool []*PopulationMember) ([]*PopulationMember, *PopulationMember, error) {
	if p == nil || !slices.Equal(p.Input, populationIDs(pool)) || len(p.Next) != len(pool) {
		return nil, nil, fmt.Errorf("population snapshot does not match its frozen input")
	}
	known := make(map[string]*PopulationMember)
	for _, m := range pool {
		known[m.ID] = m
	}
	for _, c := range p.Candidates {
		if c == nil || c.Member == nil || known[c.Member.ID] != nil {
			return nil, nil, fmt.Errorf("missing or duplicate population candidate")
		}
		known[c.Member.ID] = c.Member
	}
	for _, b := range p.Births {
		if b.Accepted {
			if b.Member == nil || known[b.Member.ID] != nil {
				return nil, nil, fmt.Errorf("missing or duplicate population birth")
			}
			known[b.Member.ID] = b.Member
		}
	}
	var next []*PopulationMember
	var champion *PopulationMember
	seen := make(map[string]bool)
	for _, id := range p.Next {
		m := known[id]
		if m == nil || m.Policy.GetModel().GetId() == "" || m.Advantage.GetModel().GetId() == "" || seen[m.Policy.Model.Id] || len(m.Replay) == 0 {
			return nil, nil, fmt.Errorf("untrained or duplicate member %q in selected population", id)
		}
		seen[m.Policy.Model.Id] = true
		if id == p.Champion {
			champion = m
		}
		next = append(next, m)
	}
	if champion == nil && !p.FixedCohort || p.FixedCohort && p.Champion != "" {
		return nil, nil, fmt.Errorf("population champion is not in the selected roster")
	}
	return next, champion, nil
}

func (r *run) writePopulationFiles(pool []*PopulationMember, champion *PopulationMember, archive []PopulationArchiveEntry) error {
	if err := r.writeSelectionFiles(champion.Policy.Model, LeagueRegistry{}); err != nil {
		return err
	}
	if err := writeJSON(filepath.Join(r.dir, "population-archive.json"), archive); err != nil {
		return err
	}
	return writeJSON(filepath.Join(r.dir, "population.json"), struct {
		Champion string              `json:"champion"`
		Members  []*PopulationMember `json:"members"`
	}{champion.ID, pool})
}

func (o *runSetup) validatePopulationGeneration(g Generation, nameOf func(string) string) error {
	if o.options.PopulationFixedLines {
		return o.validateFixedCohort(g, nameOf)
	}
	p := g.Population
	size := o.options.PopulationSize
	if p == nil || p.FixedCohort || len(p.Candidates) != size || len(p.Next) != size {
		return fmt.Errorf("missing complete population record")
	}
	pool := make([]*PopulationMember, size)
	for i := range pool {
		pool[i] = &PopulationMember{ID: memberID(0, fmt.Sprintf("founder-%02d", i))}
	}
	var previous *PopulationMember
	for _, old := range o.history {
		var err error
		pool, previous, err = old.Population.resolve(pool)
		if err != nil {
			return err
		}
	}
	if previous == nil && p.EliteIn != "" || previous != nil && (p.EliteIn != previous.ID || p.Next[0] != previous.ID) {
		return fmt.Errorf("previous elite not retained")
	}
	checkpoint := func(t *wire.Trained, head string) bool {
		m := t.GetModel()
		d := o.artifacts[nameOf(m.GetPath())].Digest
		return d != "" && d == m.GetId() && m.GetHead() == head
	}
	shards := func(a []string) bool {
		if len(a) == 0 {
			return false
		}
		for _, s := range a {
			if v := o.artifacts[nameOf(s)]; v.Digest == "" || filepath.Ext(v.Name) != ".parquet" {
				return false
			}
		}
		return true
	}
	scoped := func(paths []string, prefix string) bool {
		return !slices.ContainsFunc(paths, func(path string) bool { return !strings.HasPrefix(nameOf(path), prefix+"-") })
	}
	validate := func(m *PopulationMember, full bool) error {
		if m == nil || !checkpoint(m.Policy, "policy") || !shards(m.Strategy) ||
			!scoped(m.Strategy, m.ID+"-strategy") || int64(m.StrategyRows) != m.Policy.GetSeen() ||
			m.Policy.GetPolicyLearningRate() != o.options.PolicyLearningRate {
			return fmt.Errorf("uncommitted population Policy or Strategy")
		}
		if !full {
			if m.Advantage != nil || len(m.Replay) != 0 || m.Value != nil {
				return fmt.Errorf("rejected birth published a fit or replay")
			}
			return nil
		}
		if !checkpoint(m.Advantage, "advantage") || len(m.Replay) == 0 || len(m.Replay) > o.options.PopulationReplay ||
			m.Replay[len(m.Replay)-1].Generation != g.Iteration || (m.Value != nil) != o.options.PopulationValues {
			return fmt.Errorf("invalid population Advantage, replay window or Value receipt")
		}
		var rows uint64
		for i, span := range m.Replay {
			if !shards(span.Shards) || span.Rows == 0 || span.Generation <= 0 ||
				i > 0 && span.Generation <= m.Replay[i-1].Generation ||
				i == len(m.Replay)-1 && !scoped(span.Shards, m.ID+"-regret") {
				return fmt.Errorf("uncommitted population regret shard")
			}
			rows += span.Rows
		}
		if int64(rows) != m.Advantage.GetSeen() || !validOpeningReceipt(m.Advantage, o.options.openingQuota(g.Iteration)) ||
			m.Value != nil && (!checkpoint(m.Value.Checkpoint, "value") || m.Value.Checkpoint.Model.ProfileId != m.Value.ProfileID ||
				!shards(m.Value.Shards) || !scoped(m.Value.Shards, m.ID+"-value")) {
			return fmt.Errorf("population replay or shadow Value does not match training receipt")
		}
		return nil
	}
	lineups := append(cfr.Baselines(), cfr.Lineup{Name: populationCrossplayName})
	roster := populationPolicies(pool)
	for i, c := range p.Candidates {
		if c == nil || c.Member == nil || !slices.Equal(c.Member.Parents, []string{pool[i].ID}) ||
			c.Member.ID != memberID(g.Iteration, fmt.Sprintf("learner-%02d", i)) || c.Member.Origin != "fit" ||
			!slices.Equal(c.TableDraws, populationDrawCounts(o.options.Seed, g.Iteration, i, o.options.Roots, roster)) ||
			!validPopulationScores(c.Results, o.options.EvalSeeds, lineups) {
			return fmt.Errorf("candidate %d does not match its frozen lineage", i)
		}
		if err := validate(c.Member, true); err != nil {
			return err
		}
		parent, next := pool[i].activeAdvantage(), c.Member.Advantage.Model
		behavior := populationTeacherPlan(parent, next)
		wantTeachers := describePopulationTeachers(behavior)
		if o.options.PopulationSoloTeacher {
			if !slices.Equal(wantTeachers, c.Behavior) || len(behavior) == 2 && !validPopulationScores(c.TeacherVsParent, o.options.EvalSeeds, lineups) ||
				len(behavior) == 1 && len(c.TeacherVsParent) != 0 {
				return fmt.Errorf("invalid lineage solo-teacher arena or behavior receipt")
			}
			chosen := selectPopulationTeacher(parent, next, c.TeacherVsParent)
			label := c.Member.LabelTeacher
			if label.GetId() != chosen.Id || label.GetPath() != chosen.Path || label.GetHead() != "advantage" ||
				o.artifacts[nameOf(label.GetPath())].Digest != chosen.Id {
				return fmt.Errorf("solo label is not the validated lineage teacher")
			}
			wantTeachers = []FrozenTeacher{{chosen.Id, 1}}
		} else if c.Member.LabelTeacher != nil || len(c.Behavior) != 0 || len(c.TeacherVsParent) != 0 {
			return fmt.Errorf("unexpected solo-teacher state")
		}
		if !slices.Equal(wantTeachers, c.Teachers) {
			return fmt.Errorf("Policy uses a teacher outside its own lineage")
		}
		expected := append(slices.Clone(pool[i].Replay), c.Member.Replay[len(c.Member.Replay)-1])
		expected = expected[max(0, len(expected)-o.options.PopulationReplay):]
		for j := range expected {
			if len(c.Member.Replay) != len(expected) || !slices.Equal(expected[j].Shards, c.Member.Replay[j].Shards) ||
				expected[j].Rows != c.Member.Replay[j].Rows || expected[j].Generation != c.Member.Replay[j].Generation {
				return fmt.Errorf("candidate replay did not preserve its lineage")
			}
		}
	}
	baseID := rankPopulation(p.Candidates)[0].Member.ID
	if previous != nil {
		baseID = previous.ID
	}
	if p.Next[0] != baseID || len(p.Survivors) > min(2, size-1) {
		return fmt.Errorf("invalid population elite or survivor slots")
	}
	for i, id := range p.Survivors {
		if p.Next[i+1] != id || !slices.ContainsFunc(p.Candidates, func(c *PopulationCandidate) bool {
			return c.Member.ID == id && (previous == nil || populationAdmit(c.Results))
		}) {
			return fmt.Errorf("unselected or ineligible population survivor")
		}
	}
	births := 0
	if len(p.Survivors) == 2 && size > 3 {
		births = size - 3
	}
	if len(p.Births) != births {
		return fmt.Errorf("wrong number of recorded population breeding attempts")
	}
	parents := append([]string{baseID}, p.Survivors...)
	for i, b := range p.Births {
		if err := validate(b.Member, b.Accepted); err != nil {
			return err
		}
		kind := [2]string{"distill", "crossover"}[i]
		isCross := kind == "crossover"
		if b.Member.ID != memberID(g.Iteration, kind) || b.Member.Origin != kind || b.Member.LabelTeacher != nil ||
			!slices.Equal(b.Member.Parents, parents) ||
			b.Accepted != slices.Contains(p.Next, b.Member.ID) || isCross != b.Member.Policy.GetPolicyInitialized() ||
			!validPopulationScores(b.Results, o.options.EvalSeeds, lineups) || b.Accepted && len(b.Member.Replay) != 1 ||
			isCross != (b.Control != nil) || isCross != (b.Block != nil) ||
			isCross && (!checkpoint(b.Control, "policy") || !b.Control.GetPolicyInitialized() ||
				!validPopulationScores(b.Crossover, o.options.EvalSeeds, lineups)) {
			return fmt.Errorf("population child inherited somebody else's replay or lost its crossover control")
		}
		if isCross {
			_, blocks := o.options.policyShape()
			if *b.Block != (g.Iteration-1)%blocks {
				return fmt.Errorf("invalid crossover block")
			}
		}
	}
	_, champion, err := p.resolve(pool)
	if err != nil {
		return err
	}
	if !checkpoint(g.Policy, "policy") || !checkpoint(g.Advantage, "advantage") ||
		g.Policy.Model.Id != champion.Policy.Model.Id || g.Advantage.Model.Id != champion.Advantage.Model.Id {
		return fmt.Errorf("published Policy/Advantage is not the selected population champion")
	}
	if champion.ID != baseID && (previous == nil || !slices.Contains(p.Survivors, champion.ID) ||
		!slices.ContainsFunc(p.Candidates, func(c *PopulationCandidate) bool {
			return c.Member.ID == champion.ID && populationPromote(c.Results)
		})) {
		return fmt.Errorf("population champion was not promoted by the fixed arena")
	}
	return nil
}
