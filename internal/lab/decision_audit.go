package lab

import (
	"context"
	"fmt"
	"math"
	"math/bits"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/poker"
	"pokerlab/internal/wire"
)

type DecisionAuditOptions struct {
	Run, Baseline           string
	Generation, BaselineGen int
	Python                  string
	Blocks                  int
	Seed                    uint64
}

type DecisionAuditReport struct {
	Protocol string           `json:"protocol"`
	Device   string           `json:"device"`
	Seed     uint64           `json:"seed"`
	Blocks   int              `json:"blocks_per_case"`
	Gap95PP  float64          `json:"simultaneous_95_gap_radius_pp"`
	Fixtures []DecisionCase   `json:"fixtures"`
	Cohorts  []DecisionCohort `json:"cohorts"`
}

type DecisionCase struct {
	ID          string           `json:"id"`
	Players     int              `json:"players"`
	Board       []string         `json:"board"`
	HeroCards   []string         `json:"hero_cards"`
	HeroSeat    int              `json:"hero_seat"`
	Stacks      [3]int           `json:"start_stacks"`
	Hand        int              `json:"hand"`
	Level       int              `json:"blind_level"`
	ClockStart  int              `json:"hand_start_seconds"`
	Pot         int              `json:"pot"`
	ToCall      int              `json:"to_call"`
	Prefix      []int            `json:"prefix_action_slots"`
	Range       string           `json:"rival_range"`
	FixedHoles  [][]string       `json:"fixed_hidden_holes,omitempty"`
	ValueCombos int              `json:"value_or_any_combos,omitempty"`
	BluffCombos int              `json:"bluff_combos,omitempty"`
	Expected    int              `json:"expected_slot"`
	MinMass     float64          `json:"expected_min_mass,omitempty"`
	Best        int              `json:"reference_best_slot"`
	Actions     []DecisionAction `json:"legal_actions"`
}

type DecisionAction struct {
	Slot   int     `json:"slot"`
	Name   string  `json:"name"`
	To     int     `json:"raise_to,omitempty"`
	WinPct float64 `json:"reference_win_pct"`
	GapPP  float64 `json:"gap_to_best_pp"`
	Bad    bool    `json:"clearly_worse"`
}

type DecisionCohort struct {
	Run        string         `json:"run"`
	Generation int            `json:"generation"`
	Arm        string         `json:"leaf"`
	Lines      []DecisionLine `json:"lines"`
}

type DecisionLine struct {
	Lineage         string               `json:"lineage"`
	Policy          string               `json:"policy_sha256"`
	Advantage       string               `json:"advantage_sha256"`
	Value           string               `json:"value_sha256"`
	Decisions       []DecisionPrediction `json:"decisions"`
	ValueExamples   []DecisionBoundary   `json:"public_value_examples"`
	ValueValidation ValueValidation      `json:"committed_held_out_value_validation"`
}

type DecisionPrediction struct {
	Fixture          string           `json:"fixture"`
	Policy           cfr.Distribution `json:"policy"`
	Advantage        cfr.Distribution `json:"advantage_regret_matching"`
	AdvantageTop     int              `json:"advantage_top_slot"` // -1 for an exact tie
	PolicyLossPP     float64          `json:"policy_decision_loss_pp"`
	AdvantageLossPP  float64          `json:"advantage_decision_loss_pp"`
	PolicyBadMass    float64          `json:"policy_clearly_worse_mass"`
	AdvantageBadMass float64          `json:"advantage_clearly_worse_mass"`
	PolicyPass       *bool            `json:"policy_pass,omitempty"`
	AdvantagePass    *bool            `json:"advantage_pass,omitempty"`
}

type DecisionBoundary struct {
	Fixture string     `json:"fixture"`
	Stack   [3]int     `json:"start_stack_by_seat"`
	Winner  [3]float64 `json:"winner_probability_by_seat"`
}

var decisionActionNames = [poker.ActionCount]string{"fold", "call", "min_raise", "half_pot_raise", "pot_raise", "all_in"}

func decisionGapRadius(blocks, comparisons int) float64 {
	// Paired indicators differ in [-1,1]. Union-bound all unordered action
	// pairs across all fixtures, so selecting the empirical best is allowed.
	return 100 * math.Sqrt(2*math.Log(2*float64(comparisons)/0.05)/float64(blocks))
}

func checkCallAudit(_ context.Context, _ poker.State, _ []byte) (cfr.Distribution, error) {
	return cfr.Distribution{1: 1}, nil
}

func decisionReference(ctx context.Context, f decisionFixture, blocks int, seed uint64, radius float64) (DecisionCase, error) {
	s := f.state
	out := DecisionCase{ID: f.id, Players: s.Active(), Board: auditCardNames(f.board[:]),
		HeroCards: auditCardNames(f.holes[f.hero][:]), HeroSeat: f.hero, Stacks: f.stacks, Hand: s.Hand,
		Level: s.Level, ClockStart: s.HandStart, Pot: s.Pot(), ToCall: s.ToCall(), Prefix: f.slots,
		Range: f.rangeLabel, ValueCombos: len(f.values), BluffCombos: len(f.bluffs), Expected: f.expected}
	if f.hard {
		out.MinMass = 0.95
	}
	if len(f.values) == 0 {
		out.FixedHoles = make([][]string, poker.Seats)
		for i, h := range f.holes {
			if i != f.hero {
				out.FixedHoles[i] = auditCardNames(h[:])
			}
		}
	}
	v, err := s.SearchPublic()
	if err != nil {
		return out, err
	}
	grid, mask := v.Grid()
	var wins [poker.ActionCount]int
	counters := new(cfr.Counters)
	table := cfr.Table{checkCallAudit, checkCallAudit, checkCallAudit}
	evaluate := cfr.SettledTournamentRollout(table, counters)
	for n := range blocks {
		if err := ctx.Err(); err != nil {
			return out, err
		}
		key := poker.Seed(seed, uint64(n))
		holes := f.holes
		if len(f.values) != 0 {
			rng := poker.RNG(poker.Seed(key, 1))
			bucket := f.values
			if len(f.bluffs) != 0 && rng.IntN(4) == 0 {
				bucket = f.bluffs
			}
			holes[1] = bucket[rng.IntN(len(bucket))]
		}
		world, err := v.World(holes, poker.Seed(key, 2))
		if err != nil {
			return out, err
		}
		for slot, a := range grid {
			if mask&(1<<slot) == 0 {
				continue
			}
			next, err := world.NextInHand(a)
			if err != nil {
				return out, err
			}
			for !next.Terminal() {
				// Only scripted check/call responses after the tested action.
				next, err = next.NextInHand(poker.Action{Kind: poker.CheckCall})
				if err != nil {
					return out, err
				}
			}
			value, err := evaluate(ctx, next, f.hero, key)
			if err != nil {
				return out, err
			}
			wins[slot] += int(value)
		}
	}
	out.Best = bits.TrailingZeros8(mask)
	for slot := range grid {
		if mask&(1<<slot) != 0 && wins[slot] > wins[out.Best] {
			out.Best = slot
		}
	}
	for slot, a := range grid {
		if mask&(1<<slot) == 0 {
			continue
		}
		gap := 100 * float64(wins[out.Best]-wins[slot]) / float64(blocks)
		name := decisionActionNames[slot]
		if slot == 1 && s.ToCall() == 0 {
			name = "check"
		}
		out.Actions = append(out.Actions, DecisionAction{Slot: slot, Name: name, To: a.To,
			WinPct: 100 * float64(wins[slot]) / float64(blocks), GapPP: gap, Bad: gap > radius})
	}
	return out, nil
}

func checkAuditProbabilities(prob []float64, mask uint8) error {
	var sum float64
	for i, p := range prob {
		if !(p >= 0 && p <= 1) || mask&(1<<i) == 0 && p != 0 {
			return fmt.Errorf("invalid probability at slot %d: %g (legal mask %06b)", i, p, mask)
		}
		sum += p
	}
	if math.Abs(sum-1) > 1e-9 {
		return fmt.Errorf("distribution sums to %g", sum)
	}
	return nil
}

func decisionPrediction(f DecisionCase, p, a cfr.Distribution) DecisionPrediction {
	out := DecisionPrediction{Fixture: f.ID, Policy: p, Advantage: a, AdvantageTop: -1}
	hi := -1.0
	for _, action := range f.Actions {
		i := action.Slot
		out.PolicyLossPP += p[i] * action.GapPP
		out.AdvantageLossPP += a[i] * action.GapPP
		if action.Bad {
			out.PolicyBadMass += p[i]
			out.AdvantageBadMass += a[i]
		}
		if a[i] > hi {
			hi, out.AdvantageTop = a[i], i
		} else if a[i] == hi {
			out.AdvantageTop = -1
		}
	}
	if f.MinMass > 0 {
		passed, advPassed := p[f.Expected] >= f.MinMass, a[f.Expected] >= f.MinMass
		out.PolicyPass, out.AdvantagePass = &passed, &advPassed
	}
	return out
}

// AuditDecisions reads only committed generations and never attaches to a live
// worker or opens training datasets. The reference is fixed across cohorts.
func AuditDecisions(ctx context.Context, opt DecisionAuditOptions) (DecisionAuditReport, error) {
	out := DecisionAuditReport{Protocol: "frozen-decision-fixtures-v1", Seed: opt.Seed, Blocks: opt.Blocks}
	if opt.Python == "" || opt.Seed == 0 || opt.Blocks < 1024 || opt.Blocks > 1<<18 ||
		(opt.Baseline == "") != (opt.BaselineGen == 0) {
		return out, fmt.Errorf("invalid decision audit options")
	}
	main, err := loadFixedPrefix(ctx, opt.Run, opt.Generation)
	if err != nil {
		return out, err
	}
	ids := []string{opt.Run}
	setups := []runSetup{main}
	if opt.Baseline != "" {
		base, err := loadFixedPrefix(ctx, opt.Baseline, opt.BaselineGen)
		if err != nil {
			return out, err
		}
		if !sameArenaRules(main.rules, base.rules) {
			return out, fmt.Errorf("baseline and candidate rules differ")
		}
		ids, setups = append(ids, opt.Baseline), append(setups, base)
	}
	for _, setup := range setups {
		if setup.options.MatchedHandLeaf == "" {
			return out, fmt.Errorf("decision audit requires matched fixed cohorts")
		}
	}
	fixtures, err := decisionFixtures(main.rules)
	if err != nil {
		return out, err
	}
	for i, setup := range setups {
		cohort, device, err := auditDecisionCohort(ctx, ids[i], setup, opt.Python, fixtures)
		if err != nil {
			return out, err
		}
		out.Device = device
		out.Cohorts = append(out.Cohorts, cohort)
	}
	var comparisons int
	for _, f := range fixtures {
		_, mask := f.state.Grid()
		n := bits.OnesCount8(mask)
		comparisons += n * (n - 1) / 2
	}
	out.Gap95PP = decisionGapRadius(opt.Blocks, comparisons)
	for i, f := range fixtures {
		ref, err := decisionReference(ctx, f, opt.Blocks, poker.Seed(opt.Seed, uint64(i)), out.Gap95PP)
		if err != nil {
			return out, fmt.Errorf("%s: %w", f.id, err)
		}
		if ref.Best != ref.Expected {
			return out, fmt.Errorf("%s: scripted expectation disagrees with reference: expected %d, got %+v", f.id, f.expected, ref.Actions)
		}
		out.Fixtures = append(out.Fixtures, ref)
		for j := range out.Cohorts {
			for k := range out.Cohorts[j].Lines {
				p := &out.Cohorts[j].Lines[k].Decisions[i]
				*p = decisionPrediction(ref, p.Policy, p.Advantage)
			}
		}
	}
	return out, nil
}

func auditDecisionCohort(ctx context.Context, id string, setup runSetup, python string, fixtures []decisionFixture) (DecisionCohort, string, error) {
	g := setup.history[len(setup.history)-1]
	out := DecisionCohort{Run: id, Generation: g.Iteration, Arm: setup.options.MatchedHandLeaf}
	hub := neural.NewHub()
	hub.SetCheckpointSource(setup.objects.Download)
	var models []*wire.Model
	for _, c := range g.Population.Candidates {
		m := c.Member
		models = append(models, m.Policy.GetModel(), m.Advantage.GetModel(), memberValue(m))
	}
	if err := cfr.Parallel(ctx, len(models), 2, func(ctx context.Context, i int) error {
		return setup.objects.RegisterCheckpoint(ctx, models[i].Path, models[i].Id)
	}); err != nil {
		return out, "", err
	}
	device, stop, err := startAuditWorker(ctx, hub, python, "cpu", 3)
	if err != nil {
		return out, "", err
	}
	defer stop()
	b := neural.NewBatcher(ctx, auditBatchConfig(), hub.Infer)
	defer b.Close()
	for i, c := range g.Population.Candidates {
		m := c.Member
		policy, adv, value := models[3*i], models[3*i+1], models[3*i+2]
		policyAgent, advAgent := cfr.Network(b, policy), cfr.Network(b, adv)
		line := DecisionLine{Lineage: m.Lineage, Policy: policy.Id, Advantage: adv.Id,
			Value: value.Id, ValueValidation: m.Value.Validation}
		for _, f := range fixtures {
			v, err := f.state.SearchPublic()
			if err != nil {
				return out, "", err
			}
			s := v.Decision()
			_, mask := s.Grid()
			p, err := policyAgent(ctx, s, nil)
			if err != nil {
				return out, "", err
			}
			a, err := advAgent(ctx, s, nil)
			if err != nil {
				return out, "", err
			}
			for _, dist := range []cfr.Distribution{p, a} {
				if err := checkAuditProbabilities(dist[:], mask); err != nil {
					return out, "", fmt.Errorf("%s/%s/%s: %w", id, m.Lineage, f.id, err)
				}
			}
			line.Decisions = append(line.Decisions, DecisionPrediction{Policy: p, Advantage: a})
		}
		model, err := cfr.BindBoundaryModel(b, value, m.Value.ProfileID)
		if err != nil {
			return out, "", err
		}
		for _, f := range fixtures {
			switch f.id {
			case "nuts-ace-quads", "price-cheap", "side-pot-save":
				boundary, err := cfr.PublicBoundary(f.start)
				if err != nil {
					return out, "", err
				}
				p, err := model.Predict(ctx, boundary)
				if err != nil {
					return out, "", err
				}
				if err := checkAuditProbabilities(p[:], boundary.Live); err != nil {
					return out, "", err
				}
				example := DecisionBoundary{Fixture: f.id, Stack: f.stacks}
				for seat := range example.Winner {
					example.Winner[seat] = p[f.start.RelativeSeat(seat)]
				}
				line.ValueExamples = append(line.ValueExamples, example)
			}
		}
		out.Lines = append(out.Lines, line)
	}
	return out, device, nil
}
