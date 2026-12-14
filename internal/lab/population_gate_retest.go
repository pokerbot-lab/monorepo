package lab

import (
	"cmp"
	"context"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"slices"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/wire"
)

type PopulationGateTrial struct {
	Kind       string        `json:"kind"`
	Generation int           `json:"generation"`
	Member     string        `json:"member"`
	Candidate  *wire.Model   `json:"candidate"`
	Control    *wire.Model   `json:"incumbent"`
	Roster     []*wire.Model `json:"frozen_dev_opponents"`
	Original   []cfr.Score   `json:"original_dev_scores"`
	Retest     []cfr.Score   `json:"new_dev_scores,omitempty"`
	Passed     bool          `json:"passed_same_gate_on_retest"`
}

type PopulationGateRetestReport struct {
	Protocol      string                `json:"protocol"`
	Directory     string                `json:"artifact_directory"`
	Source        string                `json:"source_run"`
	Options       PolicyScaleOptions    `json:"options"`
	PerKind       int                   `json:"trials_per_kind"`
	SelectionRule string                `json:"retrospective_selection_rule"`
	Device        string                `json:"device,omitempty"`
	Trials        []PopulationGateTrial `json:"trials"`
}

// AuditPopulationGates diagnoses missed promotions. Selection is confined
// to the original internal scores, with the exact original model pair and
// opponent slots frozen for a larger fresh arena. No model is promoted.
func AuditPopulationGates(ctx context.Context, o PolicyScaleOptions, perKind int) (PopulationGateRetestReport, error) {
	var out PopulationGateRetestReport
	if o.Manifest == "" || o.Directory == "" || o.Python == "" || o.Workers < 1 || o.Workers > 512 ||
		o.Blocks < 1024 || o.Blocks > 8192 || len(o.Opponents) != 0 || o.Generation != 0 || perKind < 1 || perKind > 5 {
		return out, fmt.Errorf("gate retest needs a stopped population, 1024–8192 blocks and 1–5 rejected candidates per kind")
	}
	source, _, objects, err := loadStoppedPopulation(ctx, o.Manifest)
	if err != nil {
		return out, err
	}
	if !source.Options.PopulationSoloTeacher {
		return out, fmt.Errorf("this gate retest expects a solo-teacher population")
	}
	trials, err := planPopulationGateTrials(source.Status.History, source.Options.PopulationSize, perKind)
	if err != nil {
		return out, err
	}
	if len(trials) == 0 {
		return out, fmt.Errorf("no rejected population proposals to retest")
	}
	base, err := filepath.Abs(o.Directory)
	if err != nil {
		return out, err
	}
	if err := os.MkdirAll(base, 0755); err != nil {
		return out, err
	}
	dir, err := os.MkdirTemp(base, "population-gates-")
	if err != nil {
		return out, err
	}
	out = PopulationGateRetestReport{Protocol: "frozen-rejected-population-gates-v1", Directory: dir, Source: source.Status.Run,
		Options: o, PerKind: perKind, Trials: trials, SelectionRule: "top rejected mean delta per kind on the original internal arenas, then earlier generation and member ID; no holdout used"}
	if err := writeJSON(filepath.Join(dir, "plan.json"), out); err != nil {
		return out, err
	}
	local := make(map[string]*wire.Model)
	stage := func(m *wire.Model) (*wire.Model, error) {
		if existing := local[m.Id]; existing != nil {
			return existing, nil
		}
		if err := objects.RegisterCheckpoint(ctx, m.Path, m.Id); err != nil {
			return nil, err
		}
		x, err := stagePolicyModel(ctx, dir, m.Head+"-"+m.Id, m, objects)
		if err == nil {
			local[m.Id] = x
		}
		return x, err
	}
	hub := neural.NewHub()
	device, stop, err := startAuditWorker(ctx, hub, o.Python, o.Device, 20)
	if err != nil {
		return out, err
	}
	defer stop()
	out.Device = device
	b := neural.NewBatcher(ctx, auditBatchConfig(), hub.Infer)
	defer b.Close()
	for i := range out.Trials {
		t := &out.Trials[i]
		candidate, err := stage(t.Candidate)
		if err != nil {
			return out, err
		}
		incumbent, err := stage(t.Control)
		if err != nil {
			return out, err
		}
		var roster []*wire.Model
		for _, m := range t.Roster {
			x, err := stage(m)
			if err != nil {
				return out, err
			}
			roster = append(roster, x)
		}
		cfg := o
		cfg.Seed = poker.Seed(o.Seed, 879, uint64(i))
		lineups := append(cfr.Baselines(), populationLineup(&run{batcher: b}, roster))
		t.Retest, err = evaluateFrozenPair(ctx, source.Rules, cfg, b, lineups, candidate, incumbent, 879, o.Blocks)
		if err != nil {
			return out, err
		}
		t.Passed = populationPromote(t.Retest)
		log.Printf("population gate retest %s %s: %+0.2f pp -> %+0.2f pp, gate=%v",
			t.Kind, t.Member, populationArenaMean(t.Original), populationArenaMean(t.Retest), t.Passed)
		if err := writeJSON(filepath.Join(dir, fmt.Sprintf("trial-%02d.json", i)), t); err != nil {
			return out, err
		}
	}
	return out, writeJSON(filepath.Join(dir, "report.json"), out)
}

func planPopulationGateTrials(history []Generation, size, perKind int) ([]PopulationGateTrial, error) {
	pool := make([]*PopulationMember, size)
	for i := range pool {
		pool[i] = &PopulationMember{ID: memberID(0, fmt.Sprintf("founder-%02d", i))}
	}
	var incumbent *PopulationMember
	var teachers, policies []PopulationGateTrial
	for _, g := range history {
		p := g.Population
		if incumbent != nil {
			input := populationPolicies(pool)
			var fitted []*wire.Model
			for _, c := range p.Candidates {
				fitted = append(fitted, c.Member.Policy.Model)
			}
			for i, c := range p.Candidates {
				m := c.Member
				if len(c.TeacherVsParent) > 0 && !populationPromote(c.TeacherVsParent) {
					teachers = append(teachers, PopulationGateTrial{Kind: "teacher", Generation: g.Iteration, Member: m.ID,
						Candidate: m.Advantage.Model, Control: pool[i].activeAdvantage(), Roster: input, Original: c.TeacherVsParent})
				}
				if !populationPromote(c.Results) {
					policies = append(policies, PopulationGateTrial{Kind: "policy", Generation: g.Iteration, Member: m.ID,
						Candidate: m.Policy.Model, Control: incumbent.Policy.Model, Roster: fitted, Original: c.Results})
				}
			}
		}
		var err error
		pool, incumbent, err = p.resolve(pool)
		if err != nil {
			return nil, err
		}
	}
	best := func(x []PopulationGateTrial) []PopulationGateTrial {
		slices.SortFunc(x, func(a, b PopulationGateTrial) int {
			if delta := cmp.Compare(populationArenaMean(b.Original), populationArenaMean(a.Original)); delta != 0 {
				return delta
			}
			if generation := cmp.Compare(a.Generation, b.Generation); generation != 0 {
				return generation
			}
			return cmp.Compare(a.Member, b.Member)
		})
		return x[:min(perKind, len(x))]
	}
	return append(best(teachers), best(policies)...), nil
}
