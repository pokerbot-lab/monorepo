package lab

import (
	"context"
	"fmt"
	"slices"
	"strings"

	"pokerlab/internal/ledger"
	"pokerlab/internal/objectstore"
)

// The committed generation plus immutable receipt is the source of truth
// for retirement, even if the process dies before removing the payload.
func retiredMatchedArtifacts(o Options, history []Generation, store *objectstore.Store) (map[string]bool, error) {
	retired := make(map[string]bool)
	if o.MatchedHandLeaf == "" || len(history) == 0 {
		return retired, nil
	}
	if store == nil {
		return nil, fmt.Errorf("matched artifact retention requires managed storage")
	}
	return matchedRetirementPlan(history, store.Name)
}

func matchedRetirementPlan(history []Generation, nameOf func(string) string) (map[string]bool, error) {
	retired := make(map[string]bool)
	if len(history) == 0 {
		return retired, nil
	}
	last := history[len(history)-1].Iteration
	for _, g := range history {
		if g.Population == nil || !g.Population.FixedCohort || len(g.Population.Candidates) != 5 {
			return nil, fmt.Errorf("invalid matched cohort for artifact retention")
		}
		for i, c := range g.Population.Candidates {
			if c == nil || c.Member == nil || c.Member.Value == nil ||
				c.Member.ID != memberID(g.Iteration, fmt.Sprintf("learner-%02d", i)) {
				return nil, fmt.Errorf("invalid matched lineage for artifact retention")
			}
			m := c.Member
			for _, stage := range []struct {
				kind  string
				paths []string
			}{{"strategy", m.Strategy}, {"value", m.Value.Shards}} {
				for part, path := range stage.paths {
					name := nameOf(path)
					key := fmt.Sprintf("%s-%s-%04d-%05d", m.ID, stage.kind, g.Iteration, part)
					if !fixedTaskArtifact(name, key, ".parquet") {
						return nil, fmt.Errorf("refusing to retire unexpected matched %s payload %q", stage.kind, path)
					}
					retired[name] = true
				}
			}
			if g.Iteration > last-retainedCohortWeights {
				continue
			}
			for _, head := range []struct {
				kind string
				ref  string
			}{{"advantage", m.Advantage.GetModel().GetPath()}, {"policy", m.Policy.GetModel().GetPath()},
				{"value", memberValue(m).GetPath()}} {
				name := nameOf(head.ref)
				key := fmt.Sprintf("%s-%s-%04d", m.ID, head.kind, g.Iteration)
				if !fixedTaskArtifact(name, key, ".pt") {
					return nil, fmt.Errorf("refusing to retire unexpected matched %s checkpoint %q", head.kind, head.ref)
				}
				retired[name] = true
			}
		}
	}
	return retired, nil
}

func (r *run) expireCommittedMatchedPayloads(ctx context.Context, receipts map[string]ledger.Artifact) error {
	if r.options.MatchedHandLeaf == "" || len(r.history) == 0 {
		return nil
	}
	window := r.history[max(0, len(r.history)-retainedCohortWeights-1):]
	now, err := retiredMatchedArtifacts(r.options, window, r.objects)
	if err != nil {
		return err
	}
	before, err := retiredMatchedArtifacts(r.options, window[:len(window)-1], r.objects)
	if err != nil {
		return err
	}
	names := make([]string, 0, len(now))
	for name := range now {
		if !before[name] {
			names = append(names, name)
		}
	}
	slices.Sort(names)
	for _, name := range names {
		a := receipts[name]
		if a.Name != name || a.Bytes <= 0 || a.Digest == "" {
			return fmt.Errorf("retired matched payload lacks a committed receipt: %s", name)
		}
		if _, err := removeLocalRetired(r.dir, name); err != nil {
			return err
		}
		if err := r.objects.RemoveArtifact(ctx, name); err != nil {
			return err
		}
		if strings.HasSuffix(name, ".parquet") {
			r.budget.ReleaseScratch(a.Bytes)
		}
	}
	return nil
}
