package lab

import (
	"fmt"

	"pokerlab/internal/cfr"
	"pokerlab/internal/poker"
	"pokerlab/internal/traverse"
	"pokerlab/internal/wire"
)

const retainedCohortWeights = 3

type MatchedHandStats struct {
	Leaf      string `json:"leaf"`
	Settled   uint64 `json:"settled_leaves"`
	Aborted   uint64 `json:"aborted_roots"`
	Rollouts  uint64 `json:"rollout_leaves"`
	TailNodes uint64 `json:"rollout_nodes"`
	Values    uint64 `json:"value_leaves"`
	Exact     uint64 `json:"exact_leaves"`
	Chips     uint64 `json:"chip_leaves"`
}

func (s *MatchedHandStats) merge(x *wire.MatchedHandCounts) {
	s.Settled += x.SettledLeaves
	s.Aborted += x.AbortedRoots
	s.Rollouts += x.RolloutLeaves
	s.TailNodes += x.RolloutNodes
	s.Values += x.ValueLeaves
	s.Exact += x.ExactLeaves
	s.Chips += x.ChipLeaves
}

func (s *MatchedHandStats) valid(o Options, it int, stage DatasetStage) bool {
	if s == nil || stage.RegretHands == nil || !acceptableFullRegretAborts(o, s.Aborted, stage.Roots) {
		return false
	}
	j := &wire.TraverseJob{MatchedHandLeaf: o.MatchedHandLeaf, Iteration: int32(it)}
	counts := &wire.TraverseCounts{Roots: stage.Roots, RegretHandReached: stage.RegretHands.Reached[:],
		Cuts: stage.ContinuationLeaves, ParallelRollouts: stage.ParallelRollouts,
		MatchedHand: &wire.MatchedHandCounts{Leaf: s.Leaf, SettledLeaves: s.Settled, AbortedRoots: s.Aborted,
			RolloutLeaves: s.Rollouts, RolloutNodes: s.TailNodes, ValueLeaves: s.Values, ExactLeaves: s.Exact, ChipLeaves: s.Chips}}
	return traverse.CheckMatchedHandReceipt(j, counts) == nil
}

func (o *Options) applyMatchedHandDefaults(explicit map[string]bool) {
	for _, field := range []struct {
		flag  string
		value int
		to    *int
	}{
		{"population-size", 5, &o.PopulationSize}, {"iterations", 8, &o.Iterations},
		{"roots", 2048, &o.Roots}, {"strategy-roots", 8192, &o.StrategyRoots},
		{"value-roots", 1024, &o.ValueRoots}, {"value-validation-roots", 256, &o.ValueValidationRoots},
		{"population-replay", terminalReplayWindow, &o.PopulationReplay},
		{"width", 256, &o.Width}, {"blocks", 5, &o.Blocks}, {"value-width", 448, &o.ValueWidth}, {"value-blocks", 5, &o.ValueBlocks},
		{"steps", 12288, &o.Steps}, {"population-value-steps", 2048, &o.PopulationValueSteps},
		{"reservoir", 650000, &o.Reservoir}, {"eval-seeds", 1024, &o.EvalSeeds},
		{"shard-size", 128, &o.ShardSize}, {"traverse-root-workers", 4, &o.TraverseRootWorkers},
		{"inference-batch", 2048, &o.InferenceBatch}, {"optimizer-checkpoint-every", 512, &o.OptimizerEvery},
		{"monitor-sample-roots", 8, &o.MonitorSampleRoots},
	} {
		if !explicit[field.flag] {
			*field.to = field.value
		}
	}
	for _, field := range []struct {
		flag string
		to   *bool
	}{
		{"population-fixed-lines", &o.PopulationFixedLines}, {"population-shadow-values", &o.PopulationValues},
		{"population-average-policy", &o.PopulationAveragePolicy}, {"exact-blind-clock", &o.ExactBlindClock},
		{"stable-advantage-inference", &o.StableAdvantageInference},
	} {
		if !explicit[field.flag] {
			*field.to = true
		}
	}
	if !explicit["seed"] {
		o.Seed = 14883278879397072296
	}
	o.ExpireRegretPayloads = !o.ArchiveExpiredRegret
	o.MatchedWarmup = !explicit["steps"] && !explicit["policy-steps"] && !explicit["population-value-steps"]
}

func (o Options) validateMatchedHand() error {
	if err := o.validateMatchedWarmRequest(); err != nil {
		return err
	}
	if o.MatchedArena != nil {
		a := o.MatchedArena
		if o.MatchedHandLeaf == "" || !curveDigest(a.RivalSHA) || a.RivalManifest == "" ||
			a.RivalIteration < 1 || a.Workers < 1 || a.Workers > 256 || a.Seed == 0 || a.Seed == o.Seed {
			return fmt.Errorf("matched milestones require an independent seed, pinned rival manifest and SHA, and 1..256 arena workers")
		}
	}
	if o.MatchedHandLeaf == "" {
		if o.MatchedWarmup {
			return fmt.Errorf("matched fit schedule without a matched hand recipe")
		}
		return nil
	}
	if !cfr.ValidMatchedHandLeaf(o.MatchedHandLeaf) || o.ArtifactBucket == "" || o.PopulationSize != 5 ||
		!o.PopulationFixedLines || !o.PopulationValues || !o.PopulationAveragePolicy || !o.ExactBlindClock ||
		!o.StableAdvantageInference || o.PopulationLateCoverage || o.PopulationReplay != terminalReplayWindow ||
		!o.ExpireRegretPayloads || o.HandChipRegret || o.FullTournamentRegret || o.guardedFullRegret() ||
		o.CommonRolloutRNG || o.TraverseRolloutWorkers != 0 || o.AdvantageOpeningQuota != 0 || o.DatasetMiB <= 0 ||
		o.TrainBatch != 64 || o.OptimizerEvery <= 0 {
		return fmt.Errorf("matched hand leaf requires chip/rollout/value, durable storage, five fixed lines, obs-v2, stable Advantage, batch 64, optimizer snapshots and two regret generations, without legacy modes")
	}
	return nil
}

func (o Options) cohortTeachers(history []Generation, slot int, current *wire.Model) []teacherPlan {
	all := fixedCohortTeachers(history, slot, current, o.PopulationAveragePolicy)
	if o.MatchedHandLeaf != "" {
		return all[max(0, len(all)-retainedCohortWeights):]
	}
	return all
}

func (o Options) cohortValueProfile(rules poker.Rules, hero *wire.Model, roster []*wire.Model) (string, error) {
	if o.MatchedHandLeaf != "" {
		return cfr.MatchedValueProfile(rules, hero, roster)
	}
	return populationValueProfile(rules, hero, roster)
}
