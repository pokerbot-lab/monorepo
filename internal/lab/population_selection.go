package lab

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"math"
	"slices"
	"strings"

	"pokerlab/internal/cfr"
	"pokerlab/internal/poker"
	"pokerlab/internal/wire"

	"google.golang.org/protobuf/types/known/wrapperspb"
)

const populationCrossplayName = "population fixed cross-play 3-max"

type PopulationArchiveEntry struct {
	ID          string      `json:"id"`
	Generation  int         `json:"generation"`
	Policy      *wire.Model `json:"policy"`
	Advantage   *wire.Model `json:"advantage"`
	ShadowValue *wire.Model `json:"shadow_value,omitempty"`
	Worst       float64     `json:"worst_anchor_win_pct"`
	Mean        float64     `json:"mean_anchor_win_pct"`
}

// The archive is a deterministic index of SHA-pinned artifacts, not a
// roster change or authorization to delete older committed checkpoints.
func advancePopulationArchive(previous []PopulationArchiveEntry, generation int, p *PopulationReport) []PopulationArchiveEntry {
	entries := slices.Clone(previous)
	anchors := len(cfr.Baselines())
	seen := make(map[string]bool, len(entries))
	for _, e := range entries {
		seen[e.Policy.Id] = true
	}
	add := func(m *PopulationMember, scores []cfr.Score) {
		if seen[m.Policy.Model.Id] || len(scores) < anchors {
			return
		}
		e := PopulationArchiveEntry{ID: m.ID, Generation: generation, Policy: m.Policy.Model, Advantage: m.Advantage.Model, Worst: 100}
		if m.Value != nil {
			e.ShadowValue = m.Value.Checkpoint.Model
		}
		for _, s := range scores[:anchors] {
			e.Worst = min(e.Worst, s.WinPct)
			e.Mean += s.WinPct / float64(anchors)
		}
		entries = append(entries, e)
		seen[e.Policy.Id] = true
	}
	for _, c := range p.Candidates {
		if p.EliteIn == "" || populationAdmit(c.Results) {
			add(c.Member, c.Results)
		}
	}
	for _, b := range p.Births {
		if b.Accepted {
			add(b.Member, b.Results)
		}
	}
	slices.SortStableFunc(entries, func(a, b PopulationArchiveEntry) int {
		if a.Worst > b.Worst || a.Worst == b.Worst && a.Mean > b.Mean {
			return -1
		}
		if a.Worst < b.Worst || a.Mean < b.Mean {
			return 1
		}
		return strings.Compare(a.ID, b.ID)
	})
	return entries[:min(archiveSize, len(entries))]
}

func populationLineup(r *run, roster []*wire.Model) cfr.Lineup {
	lineup := cfr.Lineup{Name: populationCrossplayName}
	for i, a := range roster {
		for _, b := range roster[i:] {
			lineup.Pairs = append(lineup.Pairs, [2]cfr.Agent{cfr.Network(r.batcher, a), cfr.Network(r.batcher, b)})
		}
	}
	return lineup
}

// Commit selection measurements before any dependent jobs use the parent IDs.
// A restart must not run a new stochastic arena and change a leased child.
func (r *run) populationArena(ctx context.Context, it int, label string, challenger, base *wire.Model,
	roster []*wire.Model,
) ([]cfr.Score, error) {
	baseline := cfr.Agent(cfr.Random)
	if base != nil {
		baseline = cfr.Network(r.batcher, base)
	}
	lineups := append(cfr.Baselines(), populationLineup(r, roster))
	ids := make([]string, len(roster))
	for i, m := range roster {
		ids[i] = m.Id
	}
	seeds := r.options.EvalSeeds
	key := poker.Seed(r.options.Seed, 854, uint64(it))
	plan, err := json.Marshal(struct {
		Protocol, Candidate, Control string
		Rules                        poker.Rules
		Roster                       []string
		Seed                         uint64
		Seeds                        int
	}{populationMethod, challenger.Id, checkpointName(base), r.rules, ids, key, seeds})
	if err != nil {
		return nil, err
	}
	_, saved, err := artifactTask(ctx, r, label+"-arena", "traverse", ".json", wrapperspb.Bytes(plan),
		func() *wrapperspb.BytesValue { return &wrapperspb.BytesValue{} },
		func(target taskTarget) (*wrapperspb.BytesValue, error) {
			var scores []cfr.Score
			for i, l := range lineups {
				var counts cfr.Counters
				r.monitor.Stage(it, "population-arena", label+" / "+l.Name, "seed blocks", seeds, &counts)
				s, err := cfr.Evaluate(ctx, r.rules, poker.Seed(key, uint64(i)), seeds, r.options.Workers, &counts,
					cfr.Network(r.batcher, challenger), baseline, l)
				if err != nil {
					return nil, err
				}
				scores = append(scores, s)
			}
			data, err := json.Marshal(scores)
			if err != nil {
				return nil, err
			}
			if err := writeJSON(target.local, scores); err != nil {
				return nil, err
			}
			return wrapperspb.Bytes(data), nil
		})
	if err != nil {
		return nil, err
	}
	var scores []cfr.Score
	if err := json.Unmarshal(saved.GetValue(), &scores); err != nil || !validPopulationScores(scores, seeds, lineups) {
		return nil, fmt.Errorf("invalid committed arena for %s", label)
	}
	log.Printf("%s: four paired lineups; mean %+.2f pp", label, populationArenaMean(scores))
	return scores, nil
}

func validPopulationScores(scores []cfr.Score, seeds int, lineups []cfr.Lineup) bool {
	if len(scores) != len(lineups) {
		return false
	}
	for i, s := range scores {
		if s.Seeds != seeds || s.Lineup != lineups[i].Name || s.HeadsUp != lineups[i].HeadsUp ||
			s.IntervalPct == nil || !((*s.IntervalPct)[0] <= s.DeltaPct && s.DeltaPct <= (*s.IntervalPct)[1]) {
			return false
		}
	}
	return true
}

func populationArenaMean(scores []cfr.Score) float64 {
	var sum float64
	for _, s := range scores {
		sum += s.DeltaPct
	}
	return sum / float64(len(scores))
}

// This admission test is for a complete policy, not for the small diluted
// contribution of one teacher to an ever growing mixture.
func populationAdmit(scores []cfr.Score) bool {
	if len(scores) == 0 {
		return false
	}
	for _, s := range scores {
		if s.IntervalPct == nil || (*s.IntervalPct)[1] < -3 {
			return false
		}
	}
	return true
}

func populationPromote(scores []cfr.Score) bool {
	// Conservative for the mean: require the mean of the per-lineup
	// lower bounds to be positive, and rule out a meaningful local loss.
	var loSum float64
	if len(scores) == 0 {
		return false
	}
	for _, s := range scores {
		if s.Seeds < 100 || s.IntervalPct == nil || (*s.IntervalPct)[0] < -2 {
			return false
		}
		loSum += (*s.IntervalPct)[0]
	}
	return loSum > 0
}

func rankPopulation(candidates []*PopulationCandidate) []*PopulationCandidate {
	ranked := slices.Clone(candidates)
	worst := func(c *PopulationCandidate) float64 {
		x := math.Inf(1)
		for _, s := range c.Results {
			x = min(x, s.DeltaPct)
		}
		return x
	}
	slices.SortStableFunc(ranked, func(a, b *PopulationCandidate) int {
		aWorst, bWorst := worst(a), worst(b)
		if (aWorst >= -2) != (bWorst >= -2) {
			if aWorst >= -2 {
				return -1
			}
			return 1
		}
		if aWorst < -2 && aWorst != bWorst {
			if aWorst > bWorst {
				return -1
			}
			return 1
		}
		x, y := populationArenaMean(a.Results), populationArenaMean(b.Results)
		if x != y {
			if x > y {
				return -1
			}
			return 1
		}
		return strings.Compare(a.Member.ID, b.Member.ID)
	})
	return ranked
}

func (r *run) selectPopulation(ctx context.Context, it int, p *PopulationReport, pool, learned []*PopulationMember, elite *PopulationMember) error {
	arena := populationPolicies(learned)
	var base *wire.Model
	founding := elite == nil
	if !founding {
		base = elite.Policy.Model
	}
	for _, c := range p.Candidates {
		var err error
		c.Results, err = r.populationArena(ctx, it, c.Member.ID+"-selection", c.Member.Policy.Model, base, arena)
		if err != nil {
			return err
		}
	}
	ranked := rankPopulation(p.Candidates)
	if founding {
		elite = ranked[0].Member
	}
	p.Champion = elite.ID
	used := make(map[string]bool)
	add := func(m *PopulationMember) bool {
		model := m.Policy.GetModel()
		if len(p.Next) == len(pool) || model.GetId() == "" || used[model.Id] {
			return false
		}
		p.Next = append(p.Next, m.ID)
		used[model.Id] = true
		return true
	}
	add(elite) // even if a newcomer becomes the champion, keep the old elite's bytes
	parents := []*PopulationMember{elite}
	for _, c := range ranked {
		if len(parents) == 3 || len(p.Next) == len(pool) {
			break
		}
		if (founding || populationAdmit(c.Results)) && add(c.Member) {
			p.Survivors = append(p.Survivors, c.Member.ID)
			parents = append(parents, c.Member)
			if !founding && p.Champion == elite.ID && populationPromote(c.Results) {
				p.Champion = c.Member.ID
			}
		}
	}
	if len(parents) == 3 {
		for i, kind := range []string{"distill", "crossover"} {
			if len(pool) < 4+i {
				break
			}
			birth, err := r.populationBreed(ctx, it, len(pool)+i, kind, parents, elite, arena, used)
			if err != nil {
				return err
			}
			p.Births = append(p.Births, birth)
			if birth.Accepted && !add(birth.Member) {
				return fmt.Errorf("accepted %s did not have a free, distinct population slot", kind)
			}
		}
	}
	// Never admit a failed child just to fill five slots. The prior
	// population is already validated; founders have no prior reserves.
	for _, member := range pool {
		add(member)
	}
	for _, c := range ranked {
		if founding || populationAdmit(c.Results) {
			add(c.Member)
		}
	}
	if len(p.Next) != len(pool) {
		return fmt.Errorf("only %d distinct eligible models for %d population slots", len(p.Next), len(pool))
	}
	return nil
}

func (r *run) populationBreed(ctx context.Context, it, slot int, kind string, parents []*PopulationMember, elite *PopulationMember,
	roster []*wire.Model, used map[string]bool,
) (PopulationBirth, error) {
	m := &PopulationMember{ID: memberID(it, kind), Origin: kind, Parents: populationIDs(parents)}
	out := PopulationBirth{Member: m}
	teachers := make([]teacherPlan, 0, len(parents))
	for _, p := range parents {
		teachers = append(teachers, teacherPlan{model: p.Policy.Model, weight: 1})
	}
	var err error
	m.Strategy, m.StrategyRows, err = r.populationData(ctx, it, m, m.ID, "strategy", r.options.StrategyRoots,
		r.populationPlan(it, slot, 855, nil, roster, teachers))
	if err != nil {
		return out, err
	}
	seed := poker.Seed(r.options.Seed, 856, uint64(it), uint64(slot))
	var init *wire.PolicyInit
	if kind == "crossover" {
		base, donor := parents[1].Policy.Model, parents[2].Policy.Model
		_, layers := r.options.policyShape()
		block := (it - 1) % layers
		out.Block = &block
		out.Control, err = r.fitPopulation(ctx, it, m.ID+"-control", "policy", "", m.Strategy,
			&wire.PolicyInit{Base: base}, seed, m.StrategyRows)
		if err != nil {
			return out, err
		}
		init = &wire.PolicyInit{Base: base, Donor: donor, Block: int32(block)}
	}
	m.Policy, err = r.fitPopulation(ctx, it, m.ID+"-policy", "policy", "", m.Strategy, init, seed, m.StrategyRows)
	if err != nil {
		return out, err
	}
	out.Results, err = r.populationArena(ctx, it, m.ID+"-elite", m.Policy.Model, elite.Policy.Model, roster)
	if err != nil {
		return out, err
	}
	if out.Control != nil {
		out.Crossover, err = r.populationArena(ctx, it, m.ID+"-ablation", m.Policy.Model, out.Control.Model, roster)
		if err != nil {
			return out, err
		}
	}
	out.Accepted = !used[m.Policy.Model.Id] && populationAdmit(out.Results) &&
		(out.Control == nil || populationAdmit(out.Crossover))
	if !out.Accepted {
		return out, nil
	}
	// Bootstrap the child's Advantage from its own Policy and its own
	// regret data, never a concatenation of incompatible parent targets.
	if err := r.collectPopulationRegrets(ctx, it, m, m, slot, roster); err != nil {
		return out, err
	}
	if err := r.populationAdvantage(ctx, it, slot, m); err != nil {
		return out, err
	}
	return out, r.populationShadowValue(ctx, it, slot, m, roster)
}
