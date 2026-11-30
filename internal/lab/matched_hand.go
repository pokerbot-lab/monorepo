package lab

import (
	"fmt"

	"pokerlab/internal/cfr"
	"pokerlab/internal/traverse"
	"pokerlab/internal/wire"
)

// Absolute label, including any imported starting generation.
const maxDirectChipGeneration = 256

const retainedCohortWeights = 3

// DirectAdvantageBatch is the minibatch size of new one-network runs.
const DirectAdvantageBatch = 128

// DirectAdvantageRoots is the default traversal attempts per line and generation.
const DirectAdvantageRoots = 8192

type MatchedHandStats struct {
	Leaf    string `json:"leaf"`
	Settled uint64 `json:"settled_leaves"`
	Aborted uint64 `json:"aborted_roots"`
	Chips   uint64 `json:"chip_leaves"`
}

func (s *MatchedHandStats) merge(x *wire.MatchedHandCounts) {
	s.Settled += x.SettledLeaves
	s.Aborted += x.AbortedRoots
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
			ChipLeaves: s.Chips}}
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
		{"population-replay", terminalReplayWindow, &o.PopulationReplay},
		{"width", 256, &o.Width}, {"blocks", 5, &o.Blocks},
		{"steps", 12288, &o.Steps},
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
		{"population-fixed-lines", &o.PopulationFixedLines},
		{"exact-blind-clock", &o.ExactBlindClock},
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
	o.MatchedWarmup = !explicit["steps"] && !explicit["policy-steps"]
}

// ApplyChipEVDefaults selects the sole recipe for new CLI training runs.
func (o *Options) ApplyChipEVDefaults(explicit map[string]bool) {
	o.MatchedHandLeaf = cfr.MatchedChip
	o.Continuation = cfr.MatchedChip
	o.PopulationAveragePolicy = false
	o.applyMatchedHandDefaults(explicit)
	o.DirectAdvantage = true
	o.StrategyRoots = 0
	if o.StructuredAdvantage && !explicit["blocks"] {
		o.Blocks = 6
	}
	if !explicit["roots"] {
		o.Roots = DirectAdvantageRoots
		if o.PrefixBank {
			o.Roots = PrefixBankRoots
			if o.PrefixPruneDense {
				o.Roots = PrefixBankCompactTrees
			}
		}
	}
	if o.PrefixBank && !explicit["prefix-workers"] {
		o.PrefixWorkers = traverse.MaxActiveRoots
	}
	if o.PrefixBank && !explicit["tree-workers"] {
		o.TreeWorkers = traverse.MaxActiveRoots
	}
	if !explicit["train-batch"] {
		o.TrainBatch = DirectAdvantageBatch
	}
	o.MatchedWarmup = !explicit["steps"]
	if o.ChipParent != nil && !explicit["iterations"] {
		o.Iterations = o.baseGeneration() + 1
	}
}

func (o Options) validateMatchedHand() error {
	if err := o.validateChipParentRequest(); err != nil {
		return err
	}
	if o.DirectAdvantage && (o.MatchedHandLeaf != cfr.MatchedChip || o.PopulationAveragePolicy ||
		o.StrategyRoots != 0 || o.PolicyWidth != 0 || o.PolicyBlocks != 0 || o.PolicySteps != 0 ||
		o.PolicyLearningRate != 0 || o.PolicyValidationRoots != 0) {
		return fmt.Errorf("direct Advantage is only for Chip EV and has no Strategy or Policy fit")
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
	batch := 64 // Preserve the saved batch when resuming a historical 64-row plan.
	if o.DirectAdvantage && !(o.Resume != "" && o.TrainBatch == 64) {
		batch = DirectAdvantageBatch
	}
	if o.MatchedHandLeaf != cfr.MatchedChip || o.ArtifactBucket == "" || o.PopulationSize != 5 ||
		!o.PopulationFixedLines || !o.ExactBlindClock ||
		!o.StableAdvantageInference || o.PopulationLateCoverage || o.PopulationReplay != terminalReplayWindow ||
		!o.ExpireRegretPayloads || o.HandChipRegret || o.FullTournamentRegret || o.guardedFullRegret() ||
		o.CommonRolloutRNG || o.TraverseRolloutWorkers != 0 || o.AdvantageOpeningQuota != 0 || o.DatasetMiB <= 0 ||
		o.TrainBatch != batch || o.OptimizerEvery <= 0 {
		return fmt.Errorf("Chip EV requires durable storage, five fixed lines, obs-v2, stable Advantage, batch %d, optimizer snapshots and two regret generations, without legacy modes", batch)
	}
	return nil
}

func (o Options) cohortTeachers(history []Generation, slot int, current *wire.Model) []teacherPlan {
	if o.DirectAdvantage {
		return nil
	}
	all := fixedCohortTeachers(history, slot, current, o.PopulationAveragePolicy)
	if o.MatchedHandLeaf != "" {
		return all[max(0, len(all)-retainedCohortWeights):]
	}
	return all
}
