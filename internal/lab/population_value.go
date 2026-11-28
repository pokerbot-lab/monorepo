package lab

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"time"

	"pokerlab/internal/cfr"
	"pokerlab/internal/poker"
	"pokerlab/internal/wire"
)

func (r *run) populationShadowValue(ctx context.Context, it, slot int, m *PopulationMember, roster []*wire.Model) error {
	return r.populationShadowValueFrom(ctx, it, slot, m, roster, nil)
}

func populationValueProfile(rules poker.Rules, policy *wire.Model, roster []*wire.Model) (string, error) {
	ids := make([]string, len(roster))
	for i, model := range roster {
		ids[i] = checkpointName(model)
	}
	data, err := json.Marshal(struct {
		Method, Policy string
		Roster         []string
		Rules          poker.Rules
	}{"population-public-boundary-v1", policy.GetId(), ids, rules})
	if err != nil {
		return "", err
	}
	return fmt.Sprintf("%x", sha256.Sum256(data)), nil
}

func (r *run) populationShadowValueFrom(ctx context.Context, it, slot int, m *PopulationMember, roster []*wire.Model, previous *wire.Model) error {
	if !r.options.PopulationValues {
		return nil
	}
	start := time.Now()
	profile, err := r.options.cohortValueProfile(r.rules, m.Policy.Model, roster)
	if err != nil {
		return err
	}
	paths, rows, err := r.populationData(ctx, it, m, m.ID, "value", r.options.ValueRoots,
		r.populationPlan(it, slot, 857, m.Policy.Model, roster, nil))
	if err != nil {
		return err
	}
	seed := poker.Seed(r.options.Seed, 858, uint64(it), uint64(slot))
	var t *wire.Trained
	if r.options.PopulationFixedLines {
		t, err = r.fitCohortHead(ctx, it, m.ID+"-value", "value", profile, paths, previous, seed, rows)
	} else {
		t, err = r.fitPopulation(ctx, it, m.ID+"-value", "value", profile, paths, nil, seed, rows)
	}
	if err != nil {
		return err
	}
	model, err := cfr.BindBoundaryModel(r.batcher, t.Model, profile)
	if err != nil {
		return err
	}
	validation, err := r.validateValueTables(ctx, it, func(i int) (uint64, cfr.Table) {
		root, _ := populationRoot(r.options.Seed, 859, it, slot, i, m.Policy.Model, roster)
		var table cfr.Table
		for i, model := range root.table {
			table[i] = cfr.Random
			if model != nil {
				table[i] = cfr.Network(r.batcher, model)
			}
		}
		return root.seed, table
	}, model)
	if err != nil {
		return err
	}
	m.Value = &ValueReport{Checkpoint: t, ProfileID: profile, Shards: paths,
		SetupSeconds: time.Since(start).Seconds(), Validation: validation}
	return nil
}
