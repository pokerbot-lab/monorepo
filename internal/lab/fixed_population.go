package lab

import (
	"context"
	"fmt"
	"log"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"pokerlab/internal/cfr"
	"pokerlab/internal/ledger"
	"pokerlab/internal/neural"
	"pokerlab/internal/poker"
	"pokerlab/internal/wire"
)

func fixedFounders(size int) []*PopulationMember {
	pool := make([]*PopulationMember, size)
	for i := range pool {
		pool[i] = &PopulationMember{
			ID: memberID(0, fmt.Sprintf("founder-%02d", i)), Lineage: fmt.Sprintf("line-%02d", i), Origin: "uniform",
		}
	}
	return pool
}

func fixedMilestone(it int) bool { return it == 2 || it == 4 || it == 8 }

func memberValue(m *PopulationMember) *wire.Model {
	if m.Value == nil {
		return nil
	}
	return m.Value.Checkpoint.GetModel()
}

// Each Strategy trajectory uses one teacher for its entire duration. The
// opponent draw is independent of this choice and fixed across teachers in
// the fit. A teacher thus contributes in proportion to iteration weight
// times its probability of reaching the observation, not just its weight.
// The historical models are training data sources, never active heads.
func fixedCohortTeachers(history []Generation, slot int, current *wire.Model, average bool) []teacherPlan {
	if !average {
		return []teacherPlan{{model: current, weight: 1}}
	}
	out := make([]teacherPlan, 0, len(history)+1)
	for t, g := range history {
		m := g.Population.Candidates[slot].Member
		out = append(out, teacherPlan{model: m.Advantage.Model, weight: t + 1})
	}
	return append(out, teacherPlan{model: current, weight: len(history) + 1})
}

func (r *run) fitCohortHead(ctx context.Context, it int, label, head, profile string, paths []string,
	parent *wire.Model, seed uint64, rows uint64,
) (*wire.Trained, error) {
	if rows < uint64(r.options.TrainBatch) || (parent != nil) != r.options.hasCohortParent(it) ||
		parent != nil && parent.GetHead() != head {
		return nil, fmt.Errorf("%s: cannot fit a fixed cohort head without its own replay and parent", label)
	}
	t, err := r.fitSeedFrom(ctx, it, label, head, profile, paths, nil, parent, seed)
	if err != nil {
		return nil, err
	}
	if t.GetSeen() != int64(rows) || t.GetExamples() != int64(min(rows, uint64(r.options.Reservoir))) ||
		t.GetModel().GetExactBlindClock() != (r.options.ExactBlindClock && head != "value") ||
		t.GetModel().GetStableAdvantageInference() != (r.options.StableAdvantageInference && head == "advantage") ||
		t.GetPolicyInitialized() || t.GetLineageParentId() != parent.GetId() {
		return nil, fmt.Errorf("%s: worker did not verify its cohort replay or parent", label)
	}
	return t, nil
}

func (r *run) writeFixedCohort(pop []*PopulationMember) error {
	return writeJSON(filepath.Join(r.dir, "population.json"), struct {
		Fixed   bool                `json:"fixed_cohort"`
		Members []*PopulationMember `json:"members"`
	}{true, pop})
}

func (r *run) executeFixedCohort(ctx context.Context) error {
	pool := r.options.cohortFounders()
	for _, g := range r.history {
		var err error
		pool, _, err = g.Population.resolve(pool)
		if err != nil {
			return err
		}
	}
	if len(r.history) > 0 {
		if err := r.writeFixedCohort(pool); err != nil {
			return err
		}
	}
	for it := len(r.history) + 1; it <= r.options.Iterations; it++ {
		p, err := r.fixedCohortRound(ctx, it, pool)
		if err != nil {
			return fmt.Errorf("fixed cohort iteration %d: %w", it, err)
		}
		next, _, err := p.resolve(pool)
		if err != nil {
			return err
		}
		// Publish all five triples in one generation commit; no selected
		// checkpoint or champion field is written in this experiment.
		g := Generation{Iteration: it, Continuation: "rollout", Population: p}
		var byName map[string]ledger.Artifact
		if r.store != nil {
			receipts, err := r.store.Artifacts(ctx)
			if err != nil {
				return err
			}
			byName = make(map[string]ledger.Artifact, len(receipts))
			for _, a := range receipts {
				byName[a.Name] = a
			}
			nameOf := func(path string) string {
				if r.objects != nil {
					return r.objects.Name(path)
				}
				if filepath.Dir(path) == r.dir {
					return filepath.Base(path)
				}
				return ""
			}
			check := runSetup{options: r.options, rules: r.rules, history: r.history, artifacts: byName}
			if err := check.validateFixedCohort(g, nameOf); err != nil {
				return err
			}
		}
		if err := r.publishGeneration(ctx, g); err != nil {
			return err
		}
		r.history = append(r.history, g)
		if err := r.writeFixedCohort(next); err != nil {
			return err
		}
		r.monitor.Add(g)
		if err := r.save(); err != nil {
			return err
		}
		if err := r.expireCommittedRegrets(ctx, byName); err != nil {
			return err
		}
		if err := r.expireCommittedMatchedPayloads(ctx, byName); err != nil {
			return err
		}
		pool = next
		log.Printf("fixed cohort %d: %d complete same-lineage triples, no promotions", it, len(pool))
	}
	return nil
}

func (r *run) fixedCohortRound(ctx context.Context, it int, pool []*PopulationMember) (*PopulationReport, error) {
	p := &PopulationReport{Input: populationIDs(pool), FixedCohort: true}
	roster := populationPolicies(pool)
	for i, parent := range pool {
		m := &PopulationMember{ID: memberID(it, fmt.Sprintf("learner-%02d", i)), Lineage: parent.Lineage,
			Origin: "fit", Parents: []string{parent.ID}}
		if !r.options.jointHandRegret() {
			if err := r.collectPopulationRegrets(ctx, it, m, parent, i, roster); err != nil {
				return nil, err
			}
		}
		p.Candidates = append(p.Candidates, &PopulationCandidate{Member: m,
			TableDraws: populationDrawCounts(r.options.Seed, it, i, r.options.Roots, roster)})
		p.Next = append(p.Next, m.ID)
	}
	if r.options.jointHandRegret() {
		if err := r.collectCohortChipRegrets(ctx, it, p, pool, roster); err != nil {
			return nil, err
		}
	}
	for i, c := range p.Candidates {
		m := c.Member
		var paths []string
		var rows uint64
		for _, span := range m.Replay {
			paths = append(paths, span.Shards...)
			rows += span.Rows
		}
		var err error
		m.Advantage, err = r.fitCohortHead(ctx, it, m.ID+"-advantage", "advantage", "", paths,
			pool[i].Advantage.GetModel(), poker.Seed(r.options.Seed, 851, uint64(it), uint64(i)), rows)
		if err != nil {
			return nil, err
		}
	}
	for i, c := range p.Candidates {
		m := c.Member
		teachers := r.options.cohortTeachers(r.history, i, m.Advantage.Model)
		c.Teachers = describePopulationTeachers(teachers)
		var err error
		m.Strategy, m.StrategyRows, err = r.populationData(ctx, it, m, m.ID, "strategy", r.options.StrategyRoots,
			r.populationPlan(it, i, 852, nil, roster, teachers))
		if err != nil {
			return nil, err
		}
		m.Policy, err = r.fitCohortHead(ctx, it, m.ID+"-policy", "policy", "", m.Strategy,
			pool[i].Policy.GetModel(), poker.Seed(r.options.Seed, 853, uint64(it), uint64(i)), m.StrategyRows)
		if err != nil {
			return nil, err
		}
		if r.options.MatchedHandLeaf == "" {
			if err := r.populationShadowValueFrom(ctx, it, i, m, roster, memberValue(pool[i])); err != nil {
				return nil, err
			}
		}
	}
	if r.options.MatchedHandLeaf != "" {
		// A Value trained at g is used with Policy(g) in the next round.
		// No fit may see an incomplete Policy roster.
		currentRoster := make([]*wire.Model, len(p.Candidates))
		for i, c := range p.Candidates {
			currentRoster[i] = c.Member.Policy.GetModel()
		}
		for i, c := range p.Candidates {
			if err := r.populationShadowValueFrom(ctx, it, i, c.Member, currentRoster, memberValue(pool[i])); err != nil {
				return nil, err
			}
		}
		if r.options.MonitorSampleRoots > 0 {
			r.monitor.Stage(it, "monitor-holdout", "Отложенные решения и частоты действий", "", 0, nil)
			b := neural.NewBatcher(ctx, auditBatchConfig(), r.hub.Infer)
			probe := run{options: r.options, rules: r.rules, history: r.history, batcher: b}
			probe.collectModelObservations(ctx, it, p, pool, roster)
			b.Close()
		}
	}
	if r.options.MatchedHandLeaf == "" && fixedMilestone(it) {
		frozen := r.history[0].Population.Candidates
		refs := make([]*wire.Model, len(frozen))
		for i, c := range frozen {
			refs[i] = c.Member.Policy.Model
		}
		for i, c := range p.Candidates {
			var err error
			c.Results, err = r.populationArena(ctx, it, c.Member.ID+"-cohort-measurement", c.Member.Policy.Model, refs[i], refs)
			if err != nil {
				return nil, err
			}
		}
	}
	if r.options.MatchedArena != nil && fixedMilestone(it) {
		if err := r.runMatchedArena(ctx, it, p); err != nil {
			return nil, fmt.Errorf("independent matched arena: %w", err)
		}
	}
	return p, nil
}

func fixedTaskArtifact(name, key, ext string) bool {
	attempt, ok := strings.CutPrefix(name, key+"-a")
	attempt, hasExt := strings.CutSuffix(attempt, ext)
	n, err := strconv.Atoi(attempt)
	return ok && hasExt && err == nil && n > 0 && attempt == fmt.Sprintf("%04d", n)
}

func (o *runSetup) validateFixedCohort(g Generation, nameOf func(string) string) error {
	p := g.Population
	if p == nil || !p.FixedCohort || p.Champion != "" || p.EliteIn != "" || len(p.Survivors) != 0 || len(p.Births) != 0 ||
		(p.RegretInference != nil) != o.options.jointHandRegret() || (p.RegretSeconds > 0) != o.options.jointHandRegret() ||
		len(p.Candidates) != o.options.PopulationSize || len(p.Next) != o.options.PopulationSize ||
		g.Policy != nil || g.Advantage != nil || g.Value != nil || g.Promoted || g.Continuation != "rollout" ||
		len(g.RegretShards) != 0 || len(g.StrategyShards) != 0 || len(g.Results) != 0 || len(g.DatasetStages) != 0 ||
		g.Iteration != len(o.history)+1 {
		return fmt.Errorf("fixed cohort must commit every triple without selection or split heads")
	}
	if !validMatchedArena(o.options, g.Iteration, p) {
		return fmt.Errorf("invalid or missing independent matched arena receipt")
	}
	pool := o.options.cohortFounders()
	if it := g.Iteration; it > 1 {
		for i, c := range o.history[it-2].Population.Candidates {
			pool[i] = c.Member
		}
	}
	if !slices.Equal(p.Input, populationIDs(pool)) {
		return fmt.Errorf("fixed cohort input order changed")
	}
	owns := func(paths []string, prefix string, roots int) bool {
		shardSize := o.options.ShardSize
		if roots < 1 || shardSize < 1 || len(paths) != (roots-1)/shardSize+1 {
			return false
		}
		for i, path := range paths {
			name := nameOf(path)
			key := fmt.Sprintf("%s-%04d-%05d", prefix, g.Iteration, i)
			if !fixedTaskArtifact(name, key, ".parquet") || o.artifacts[name].Digest == "" {
				return false
			}
		}
		return true
	}
	checkpoint := func(t *wire.Trained, member, head, profile string, parent *wire.Model, rows uint64) bool {
		m := t.GetModel()
		id, name := m.GetId(), nameOf(m.GetPath())
		key := fmt.Sprintf("%s-%s-%04d", member, head, g.Iteration)
		return fixedTaskArtifact(name, key, ".pt") && id != "" && id == o.artifacts[name].Digest &&
			m.GetHead() == head && m.GetProfileId() == profile && !t.GetPolicyInitialized() &&
			m.GetExactBlindClock() == (o.options.ExactBlindClock && head != "value") &&
			m.GetStableAdvantageInference() == (o.options.StableAdvantageInference && head == "advantage") &&
			t.GetLineageParentId() == parent.GetId() && t.GetSeen() == int64(rows) && t.GetExamples() == int64(min(rows, uint64(o.options.Reservoir)))
	}
	lineups := append(cfr.Baselines(), cfr.Lineup{Name: populationCrossplayName})
	roster := populationPolicies(pool)
	valueRoster := roster
	if o.options.MatchedHandLeaf != "" {
		valueRoster = make([]*wire.Model, len(p.Candidates))
		for i, c := range p.Candidates {
			if c == nil || c.Member == nil || c.Member.Policy.GetModel() == nil {
				return fmt.Errorf("missing matched Value profile Policy")
			}
			valueRoster[i] = c.Member.Policy.GetModel()
		}
	}
	for i, c := range p.Candidates {
		if c == nil || c.Member == nil {
			return fmt.Errorf("missing fixed cohort slot")
		}
		m, parent := c.Member, pool[i]
		if m.Lineage != parent.Lineage || m.ID != memberID(g.Iteration, fmt.Sprintf("learner-%02d", i)) || p.Next[i] != m.ID ||
			m.Origin != "fit" || !slices.Equal(m.Parents, []string{parent.ID}) || m.LabelTeacher != nil ||
			len(c.TeacherVsParent) != 0 || len(c.Behavior) != 0 ||
			!slices.Equal(c.TableDraws, populationDrawCounts(o.options.Seed, g.Iteration, i, o.options.Roots, roster)) ||
			!slices.Equal(c.Teachers, describePopulationTeachers(o.options.cohortTeachers(o.history, i, m.Advantage.GetModel()))) {
			return fmt.Errorf("fixed cohort slot %d borrowed a teacher or changed its lineage", i)
		}
		if o.options.MatchedHandLeaf == "" && fixedMilestone(g.Iteration) {
			if !validPopulationScores(c.Results, o.options.EvalSeeds, lineups) {
				return fmt.Errorf("missing fixed cohort milestone measurements")
			}
		} else if len(c.Results) != 0 {
			return fmt.Errorf("unexpected fixed cohort arena")
		}
		sameSpan := func(a, b PopulationReplay) bool {
			return a.Generation == b.Generation && a.Rows == b.Rows && slices.Equal(a.Shards, b.Shards)
		}
		keep := g.Iteration
		if o.options.boundedRegretReplay() {
			keep = min(keep, terminalReplayWindow)
		}
		if len(m.Replay) != keep || len(parent.Replay) < keep-1 ||
			!slices.EqualFunc(m.Replay[:keep-1], parent.Replay[len(parent.Replay)-(keep-1):], sameSpan) {
			return fmt.Errorf("fixed cohort replay changed or skipped a retained iteration")
		}
		current := m.Replay[len(m.Replay)-1]
		if current.Generation != g.Iteration || !owns(current.Shards, m.ID+"-regret", o.options.Roots) || current.Rows == 0 {
			return fmt.Errorf("invalid new fixed cohort replay")
		}
		var regretRows uint64
		for _, span := range m.Replay {
			regretRows += span.Rows
		}
		if len(m.Stages) != 3 || m.Stages[0].Kind != "regret" || m.Stages[0].Roots != uint64(o.options.Roots) ||
			m.Stages[0].Examples != current.Rows ||
			m.Stages[0].CommonRolloutRNG != o.options.CommonRolloutRNG || m.Stages[1].CommonRolloutRNG || m.Stages[2].CommonRolloutRNG ||
			m.Stages[1].Kind != "strategy" || m.Stages[1].Roots != uint64(o.options.StrategyRoots) ||
			m.Stages[1].Examples != m.StrategyRows || m.Stages[1].RegretHands != nil || m.Stages[1].LateCoverage != nil ||
			m.Stages[2].Kind != "value" || m.Stages[2].Roots != uint64(o.options.ValueRoots) ||
			m.Stages[2].RegretHands != nil || m.Stages[2].LateCoverage != nil ||
			m.Stages[1].FullRegret != nil || m.Stages[2].FullRegret != nil ||
			m.Stages[1].ChipRegret != nil || m.Stages[2].ChipRegret != nil ||
			m.Stages[1].MatchedHand != nil || m.Stages[2].MatchedHand != nil ||
			m.Value == nil || m.Value.Validation.Tournaments != o.options.ValueValidationRoots {
			return fmt.Errorf("invalid fixed cohort collection receipts")
		}
		if !m.Stages[0].validFixedRegret(o.options, g.Iteration) {
			return fmt.Errorf("fixed cohort slot %d has an inconsistent regret traversal receipt", i)
		}
		profile, err := o.options.cohortValueProfile(o.rules, m.Policy.GetModel(), valueRoster)
		if err != nil {
			return err
		}
		if !checkpoint(m.Advantage, m.ID, "advantage", "", parent.Advantage.GetModel(), regretRows) ||
			!validOpeningReceipt(m.Advantage, o.options.openingQuota(g.Iteration)) ||
			!checkpoint(m.Policy, m.ID, "policy", "", parent.Policy.GetModel(), m.StrategyRows) ||
			m.Policy.GetPolicyLearningRate() != o.options.PolicyLearningRate ||
			!checkpoint(m.Value.Checkpoint, m.ID, "value", profile, memberValue(parent), m.Stages[2].Examples) ||
			m.Value.ProfileID != profile || m.Value.Probe != nil ||
			!owns(m.Strategy, m.ID+"-strategy", o.options.StrategyRoots) || !owns(m.Value.Shards, m.ID+"-value", o.options.ValueRoots) {
			return fmt.Errorf("fixed cohort slot %d has an uncommitted head, data or wrong parent", i)
		}
	}
	_, _, err := p.resolve(pool)
	return err
}

func (s DatasetStage) validFixedRegret(o Options, it int) bool {
	if (s.MatchedHand != nil) != (o.MatchedHandLeaf != "") {
		return false
	}
	if o.FullTournamentRegret {
		return s.RegretHands == nil && s.LateCoverage == nil && s.ChipRegret == nil && !s.CommonRolloutRNG &&
			s.ContinuationLeaves == 0 && s.ParallelRollouts == 0 && s.FullRegret.Valid(s.Roots, s.Examples, s.Nodes) &&
			acceptableFullRegretAborts(o, s.FullRegret.AbortedRoots, s.Roots)
	}
	hands, late := s.RegretHands, s.LateCoverage
	if s.FullRegret != nil || !hands.valid(s.Roots, s.Examples) || (s.ChipRegret != nil) != o.HandChipRegret {
		return false
	}
	if s.MatchedHand != nil && (s.CommonRolloutRNG || !s.MatchedHand.valid(o, it, s)) {
		return false
	}
	if o.HandChipRegret && (s.ContinuationLeaves != 0 || s.ParallelRollouts != 0 || s.CommonRolloutRNG ||
		!s.ChipRegret.valid(s.Roots, hands) || !acceptableFullRegretAborts(o, s.ChipRegret.Aborted, s.Roots)) {
		return false
	}
	return (late != nil) == o.PopulationLateCoverage &&
		(late == nil || late.valid(lateRegretQuota(0, o.Roots), hands.Roots[2], hands.Reached[2], hands.Examples[2]))
}

func acceptableFullRegretAborts(o Options, aborted, attempted uint64) bool {
	if !o.boundedRegretReplay() {
		return aborted == 0
	}
	// An isolated anomaly is tolerable even in a small canary. Never train
	// on all-aborted or substantially distorted collections.
	return aborted < attempted && aborted <= max(1, attempted/20)
}
