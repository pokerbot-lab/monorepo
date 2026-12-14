package lab

import (
	"cmp"
	"context"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
)

const coverageTrainDomain = 867

type PolicyCoverageReplay struct {
	Proposal       DatasetStage              `json:"fresh_trajectory_stage"`
	ProposalShards []ScaleShard              `json:"fresh_trajectory_shards"`
	Available      [policyStrataCount]uint64 `json:"available_rows_by_geometry_then_street"`
	Control        PolicyCoverageSupplement  `json:"ordinary_supplement"`
	Postflop       PolicyCoverageSupplement  `json:"postflop_supplement"`
	VsControl      []cfr.Score               `json:"postflop_vs_ordinary,omitempty"`
	VsPublished    []cfr.Score               `json:"postflop_vs_frozen_policy,omitempty"`
}

type PolicyCoverageSupplement struct {
	Shard ScaleShard                `json:"shard"`
	Rows  [policyStrataCount]uint64 `json:"rows_by_geometry_then_street"`
}

type coverageExample struct {
	row   cfr.Example
	pos   uint64
	group int
}

type coverageReservoir struct {
	limit int
	seen  int
	rng   *rand.Rand
	keep  []coverageExample
}

func (r *coverageReservoir) add(row coverageExample) {
	clone := func(x coverageExample) coverageExample {
		x.row.Observation = slices.Clone(x.row.Observation)
		x.row.Target = slices.Clone(x.row.Target)
		return x
	}
	r.seen++
	if len(r.keep) < r.limit {
		r.keep = append(r.keep, clone(row))
	} else if j := r.rng.IntN(r.seen); j < r.limit {
		r.keep[j] = clone(row)
	}
}

// Sample ordinary and postflop cohorts from the same fresh trajectories.
// Both add exactly half their rows in each geometry. The postflop cohort
// reserves 1/16 within each geometry for actual turn/river decisions, with
// a quarter of that quota for the river. No duplicates or hand-state edits
// can be used to fill an unmet quota.
func stageCoverageSupplements(ctx context.Context, dir string, paths []string, n int, seed uint64) (PolicyCoverageReplay, error) {
	var out PolicyCoverageReplay
	if n < 128 || n%128 != 0 {
		return out, fmt.Errorf("coverage supplement size must be a positive multiple of 128")
	}
	reservoir := func(limit, index int) coverageReservoir {
		return coverageReservoir{limit: limit, rng: rand.New(rand.NewPCG(seed, uint64(index)))}
	}
	ordinary := [2]coverageReservoir{reservoir(n/2, 0), reservoir(n/2, 1)}
	flop := [2]coverageReservoir{reservoir(n/2-n/32, 2), reservoir(n/2-n/32, 3)}
	turn := [2]coverageReservoir{reservoir(3*n/128, 4), reservoir(3*n/128, 5)}
	river := [2]coverageReservoir{reservoir(n/128, 6), reservoir(n/128, 7)}
	cohorts := [4]*[2]coverageReservoir{&ordinary, &flop, &turn, &river}
	var pos uint64
	for _, path := range paths {
		err := scanPolicyShard(ctx, path, func(x cfr.Example, group int) error {
			g, street := group/4, group%4
			row := coverageExample{row: x, pos: pos, group: group}
			pos++
			out.Available[group]++
			ordinary[g].add(row)
			if street > 0 {
				cohorts[street][g].add(row)
			}
			return nil
		})
		if err != nil {
			return out, err
		}
	}
	for i, cohort := range cohorts {
		for g, r := range cohort {
			if r.seen < r.limit {
				name := [4]string{"ordinary", "flop", "turn", "river"}[i]
				return out, fmt.Errorf("insufficient fresh %s coverage for %d active seats: have %d, need %d", name, g+2, r.seen, r.limit)
			}
		}
	}
	budget := &cfr.DatasetBudget{Limit: 64 << 20}
	for i, rs := range [][]*[2]coverageReservoir{cohorts[:1], cohorts[1:]} {
		result := []*PolicyCoverageSupplement{&out.Control, &out.Postflop}[i]
		path := filepath.Join(dir, [2]string{"ordinary-supplement.parquet", "postflop-supplement.parquet"}[i])
		rows := make([]coverageExample, 0, n)
		for _, cohort := range rs {
			for _, r := range cohort {
				rows = append(rows, r.keep...)
			}
		}
		slices.SortFunc(rows, func(a, b coverageExample) int { return cmp.Compare(a.pos, b.pos) })
		if err := cfr.WriteShard(ctx, path, budget, func(emit func(cfr.Example) error) error {
			for _, x := range rows {
				result.Rows[x.group]++
				if err := emit(x.row); err != nil {
					return err
				}
			}
			return nil
		}); err != nil {
			return out, err
		}
		a, err := inspectArtifact(ctx, path)
		if err != nil {
			return out, err
		}
		result.Shard = ScaleShard{LocalPath: path, SHA256: a.Digest, Bytes: a.Bytes}
	}
	return out, nil
}

func collectPolicyCoverage(ctx context.Context, dir string, o PolicyTuneOptions, source manifest,
	hub *neural.Hub, teachers []teacherPlan, roster leagueRoster,
) (PolicyCoverageReplay, error) {
	raw := filepath.Join(dir, "fresh-strategy")
	if err := os.Mkdir(raw, 0700); err != nil {
		return PolicyCoverageReplay{}, err
	}
	opt := source.Options
	opt.Workers = min(16, opt.Workers)
	opt.TraverseRootWorkers = min(128, opt.rootWorkers())
	opt.TraverseRolloutWorkers = 0
	opt.Traverser = "inline"
	b := neural.NewBatcher(ctx, opt.batcherConfig(), hub.Infer)
	defer b.Close()
	r := run{options: opt, rules: source.Rules, dir: raw, batcher: b, monitor: NewMonitor("replay-coverage", o.Generation, b)}
	r.budget.Limit = 512 << 20
	plan := r.strategyPlan(o.Generation, coverageTrainDomain, teachers[len(teachers)-1].model, teachers, roster, &leagueDraws{})
	paths, err := r.shards(ctx, o.Generation, "coverage-proposal", "strategy", o.CoverageRoots, plan)
	if err != nil {
		return PolicyCoverageReplay{}, err
	}
	out, err := stageCoverageSupplements(ctx, dir, paths, o.CoverageRows, poker.Seed(opt.Seed, coverageTrainDomain, uint64(o.Generation)))
	if err != nil {
		return out, err
	}
	out.Proposal = r.datasetStages[0]
	var available uint64
	for _, n := range out.Available {
		available += n
	}
	if available != out.Proposal.Examples {
		return out, fmt.Errorf("fresh coverage scan did not see every emitted row")
	}
	for _, path := range paths {
		a, err := inspectArtifact(ctx, path)
		if err != nil {
			return out, err
		}
		out.ProposalShards = append(out.ProposalShards, ScaleShard{LocalPath: path, SHA256: a.Digest, Bytes: a.Bytes})
	}
	return out, nil
}
