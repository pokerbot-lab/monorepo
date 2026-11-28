package lab

import (
	"context"
	"fmt"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/wire"
)

type PrefixAuditOptions struct {
	Run       string                 `json:"run"`
	Iteration int                    `json:"frozen_iteration"`
	Lineage   int                    `json:"lineage_slot"` // -1 probes every slot.
	Roots     int                    `json:"roots_per_lineage"`
	Workers   int                    `json:"workers"`
	Epsilon   float64                `json:"uniform_proposal_share"`
	Timing    cfr.PrefixIntervention `json:"intervention"`
	Seed      uint64                 `json:"seed"`
	Python    string                 `json:"python"`
	Device    string                 `json:"requested_device"`
}

type PrefixAuditReport struct {
	Protocol string             `json:"protocol"`
	Options  PrefixAuditOptions `json:"options"`
	Schema   string             `json:"observation_schema"`
	Device   string             `json:"worker_device"`
	Roster   []string           `json:"frozen_opponent_policy_sha256_by_slot"`
	Bands    [3]string          `json:"band_order"`
	Lines    []PrefixLineAudit  `json:"lines"`
}

type PrefixLineAudit struct {
	Slot       int                `json:"lineage_slot"`
	Lineage    string             `json:"lineage"`
	Advantage  string             `json:"frozen_hero_advantage_sha256"`
	ByHandBand [3]PrefixBandAudit `json:"by_target_hand_band"`
	Roots      []PrefixRootAudit  `json:"roots_in_descriptor_order"`
}

type PrefixRootAudit struct {
	Seed      uint64 `json:"seed"`
	HeroSeat  int    `json:"hero_seat"`
	Opponents [2]int `json:"opponent_slots_clockwise"`
	cfr.RegretPrefixPair
}

type PrefixBandAudit struct {
	Attempts        int     `json:"attempts"`
	Eligible        int     `json:"eligible_predecessor_decisions"`
	ChangedAction   int     `json:"different_sampled_prefix_action"`
	NewAction       int     `json:"previously_zero_probability_action"`
	OnPolicyReached int     `json:"on_policy_reached"`
	ProposedReached int     `json:"proposal_reached"`
	OnPolicyHU      int     `json:"on_policy_reached_hu"`
	ProposedHU      int     `json:"proposal_reached_hu"`
	Gained          int     `json:"reached_only_with_exploration"`
	Lost            int     `json:"reached_only_on_policy"`
	ChangedBoundary int     `json:"different_boundary_if_both_reached"`
	UniformReach    float64 `json:"uniform_one_step_reference_reach_estimate"`
	WeightMean      float64 `json:"proposal_weight_mean"`
	WeightMax       float64 `json:"proposal_weight_max"`
	EffectiveRoots  float64 `json:"proposal_effective_roots"`
	sum, square     float64
}

// AuditCohortPrefix compares prefixes only. It writes no training rows,
// commits no new run and can read a committed snapshot during training.
func AuditCohortPrefix(ctx context.Context, o PrefixAuditOptions) (PrefixAuditReport, error) {
	out := PrefixAuditReport{Protocol: "fixed-cohort-paired-prefix-coverage-v1", Options: o,
		Bands: [3]string{"hand 1", "hands 2–9", "hands 10+"}}
	if o.Python == "" || o.Workers < 1 || o.Workers > 256 || o.Lineage < -1 ||
		o.Roots < 1 || o.Roots > 4096 || !(o.Epsilon >= .1 && o.Epsilon <= 1) ||
		o.Timing != cfr.PrefixPreceding && o.Timing != cfr.PrefixFirst {
		return out, fmt.Errorf("invalid prefix audit budget")
	}
	setup, err := loadFixedPrefix(ctx, o.Run, o.Iteration)
	if err != nil {
		return out, err
	}
	out.Schema = setup.rules.ObservationSchema()
	cp := setup.history[len(setup.history)-1].Population.Candidates
	if o.Lineage >= len(cp) {
		return out, fmt.Errorf("no lineage in slot %d", o.Lineage)
	}
	var roster, focal []*wire.Model
	for i, c := range cp {
		p := c.Member.Policy.Model
		roster = append(roster, p)
		out.Roster = append(out.Roster, p.Id)
		if o.Lineage == -1 || i == o.Lineage {
			a := c.Member.Advantage.Model
			focal = append(focal, a)
			out.Lines = append(out.Lines, PrefixLineAudit{Slot: i, Lineage: c.Member.Lineage, Advantage: a.Id,
				Roots: make([]PrefixRootAudit, o.Roots)})
		}
	}
	models := append(roster[:len(roster):len(roster)], focal...)
	err = cfr.Parallel(ctx, len(models), min(4, o.Workers), func(ctx context.Context, i int) error {
		m := models[i]
		return setup.objects.RegisterCheckpoint(ctx, m.Path, m.Id)
	})
	if err != nil {
		return out, err
	}
	hub := neural.NewHub()
	hub.SetCheckpointSource(setup.objects.Download)
	device, stop, err := startAuditWorker(ctx, hub, o.Python, o.Device, len(models))
	if err != nil {
		return out, err
	}
	defer stop()
	out.Device = device
	b := neural.NewBatcher(ctx, auditBatchConfig(), hub.Infer)
	defer b.Close()
	err = cfr.Parallel(ctx, len(focal)*o.Roots, o.Workers, func(ctx context.Context, i int) error {
		line, n := i/o.Roots, i%o.Roots
		slot := out.Lines[line].Slot
		root, pair := populationRoot(o.Seed, 884, o.Iteration, slot, n, focal[line], roster)
		var table cfr.Table
		for k, m := range root.table {
			table[k] = cfr.Network(b, m)
		}
		p, e := cfr.ProbeRegretPrefixes(ctx, setup.rules, root.seed, root.seat, table, o.Epsilon, o.Timing)
		if e == nil {
			out.Lines[line].Roots[n] = PrefixRootAudit{root.seed, root.seat, pair, p}
		}
		return e
	})
	if err != nil {
		return out, err
	}
	for i := range out.Lines {
		line := &out.Lines[i]
		for _, root := range line.Roots {
			if err := line.ByHandBand[cfr.RegretHandBand(root.TargetHand)].record(root.RegretPrefixPair, o.Epsilon); err != nil {
				return out, err
			}
		}
		for j := range line.ByHandBand {
			line.ByHandBand[j].finish()
		}
	}
	return out, nil
}

func (s *PrefixBandAudit) record(p cfr.RegretPrefixPair, epsilon float64) error {
	a, b := p.Baseline, p.Explored
	if (a.Choice == nil) != (b.Choice == nil) ||
		a.Choice != nil && (a.Choice.Legal != b.Choice.Legal || a.Choice.Uniform != b.Choice.Uniform) {
		return fmt.Errorf("arms differ before the intervention")
	}
	weight := 1.0
	if ch := b.Choice; ch != nil {
		s.Eligible++
		if a.Choice.Slot != ch.Slot {
			s.ChangedAction++
		}
		if ch.Base == 0 {
			s.NewAction++
		}
		weight = ch.Uniform / ch.Proposal
		if !(weight > 0 && weight <= 1/epsilon+1e-10) {
			return fmt.Errorf("prefix importance weight exceeds the proposal bound")
		}
	}
	s.Attempts++
	s.sum += weight
	s.square += weight * weight
	s.WeightMax = max(s.WeightMax, weight)
	if a.Reached {
		s.OnPolicyReached++
		if a.Active == 2 {
			s.OnPolicyHU++
		}
	}
	if b.Reached {
		s.ProposedReached++
		s.UniformReach += weight
		if b.Active == 2 {
			s.ProposedHU++
		}
	}
	switch {
	case a.Reached && !b.Reached:
		s.Lost++
	case !a.Reached && b.Reached:
		s.Gained++
	case p.ChangedBoundary:
		s.ChangedBoundary++
	}
	return nil
}

func (s *PrefixBandAudit) finish() {
	if s.Attempts > 0 {
		s.WeightMean = s.sum / float64(s.Attempts)
		// Self-normalized estimate (bounded, consistent; not claimed
		// exactly unbiased at finite N). Missed roots remain in the denominator.
		s.UniformReach /= s.sum
		s.EffectiveRoots = s.sum * s.sum / s.square
	}
}
