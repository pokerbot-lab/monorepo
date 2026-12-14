package lab

import (
	"context"
	"log"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
	"pokerlab/internal/wire"
)

const crossoverMethod = "one-encoder-block:v1"

type CrossoverReport struct {
	Method  string        `json:"method"`
	BaseID  string        `json:"base_id"`
	DonorID string        `json:"donor_id"`
	Block   int32         `json:"block"`
	Steps   int           `json:"steps_per_arm"`
	Control *wire.Trained `json:"control"`
	Child   *wire.Trained `json:"child"`
	Results []cfr.Score   `json:"results"`
}

func crossoverBlock(iteration, blocks int) int32 { return int32((iteration - 2) % blocks) }

func (r *run) crossover(ctx context.Context, it int, base, donor *wire.Model, shards []string, lineups []cfr.Lineup) (*CrossoverReport, error) {
	_, layers := r.options.policyShape()
	block := crossoverBlock(it, layers)
	report := &CrossoverReport{Method: crossoverMethod, BaseID: base.Id, DonorID: donor.Id,
		Block: block, Steps: r.options.policyStepBudget()}
	// Both arms use the same targets, minibatch RNG, and number of AdamW
	// updates. Only replacing a complete block differs at initialization.
	var err error
	if report.Control, err = r.fit(ctx, it, "crossover-control", "policy", "", shards, &wire.PolicyInit{Base: base}); err != nil {
		return nil, err
	}
	if report.Child, err = r.fit(ctx, it, "crossover-child", "policy", "", shards,
		&wire.PolicyInit{Base: base, Donor: donor, Block: block}); err != nil {
		return nil, err
	}
	compare := cfr.Network(r.batcher, report.Control.Model)
	child := cfr.Network(r.batcher, report.Child.Model)
	for i, lineup := range lineups {
		var counts cfr.Counters
		r.monitor.Stage(it, "crossover", lineup.Name, "seed blocks", r.options.CrossoverSeeds, &counts)
		key := poker.Seed(r.options.Seed, 740, uint64(it), uint64(i))
		score, err := cfr.Evaluate(ctx, r.rules, key, r.options.CrossoverSeeds, r.options.Workers, &counts, child, compare, lineup)
		if err != nil {
			return nil, err
		}
		report.Results = append(report.Results, score)
		log.Printf("crossover %d block %d %s: %.1f%% vs %.1f%% (%+.1f pp, %d games/side)", it, block, lineup.Name,
			score.WinPct, score.BaseWinPct, score.DeltaPct, score.GamesPerSide)
	}
	return report, nil
}
