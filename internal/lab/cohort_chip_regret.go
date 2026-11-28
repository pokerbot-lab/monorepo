package lab

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"slices"
	"time"

	"pokerlab/internal/cfr"
	"pokerlab/internal/traverse"
	"pokerlab/internal/wire"
)

// One queue, one inference window and one frozen roster for all lines.
// Admission interleaves lineages; task identity and replay order do not.
func (r *run) collectCohortChipRegrets(ctx context.Context, it int, pop *PopulationReport, parents []*PopulationMember,
	roster []*wire.Model,
) error {
	o := r.options
	rules, err := json.Marshal(r.rules)
	if err != nil {
		return err
	}
	lines, shards := len(parents), (o.Roots+o.ShardSize-1)/o.ShardSize
	type sealedShard struct {
		path  string
		stats *wire.TraverseCounts
	}
	receipts := make([]sealedShard, lines*shards)
	plans := make([]datasetPlan, lines)
	for i, parent := range parents {
		plan := r.populationPlan(it, i, 850, populationTrainingModel(parent), roster, nil)
		plan.exactBlindClock = r.rules.ExactBlindClock
		plan.wideRegretHands, plan.handChipRegret, plan.lateRegretCoverage = true, o.HandChipRegret, o.PopulationLateCoverage
		plan.matchedHandLeaf = o.MatchedHandLeaf
		if o.MatchedHandLeaf != "" && o.hasCohortParent(it) {
			plan.matchedWarmStart = it == 1
			plan.matchedRoster, plan.matchedHeroPolicy = roster, parent.Policy.GetModel()
			if o.MatchedHandLeaf == cfr.MatchedValue {
				plan.matchedValue = memberValue(parent)
				profile, err := o.cohortValueProfile(r.rules, plan.matchedHeroPolicy, roster)
				if err != nil || plan.matchedValue.GetProfileId() != profile {
					return fmt.Errorf("line %d: previous Value model does not match the frozen rollout roster", i)
				}
			}
		}
		plans[i] = plan
	}
	counts := &cfr.Counters{}
	if o.MatchedHandLeaf != "" {
		r.monitor.Stage(it, "cohort-matched-regret", "frozen lines, "+o.MatchedHandLeaf+" hand leaves", "shards", len(receipts), counts)
	} else {
		r.monitor.Stage(it, "cohort-chip-regret", "frozen lines, hand Chip EV", "shards", len(receipts), counts)
	}
	t0 := time.Now()
	window := r.batcher.StartWindowWithTimeline(o.inferenceInterval())
	err = cfr.Parallel(ctx, len(receipts), o.Workers, func(ctx context.Context, index int) error {
		i, part := index%lines, index/lines
		start, end := part*o.ShardSize, min(o.Roots, (part+1)*o.ShardSize)
		id := pop.Candidates[i].Member.ID
		name := fmt.Sprintf("%s-regret-%04d-%05d", id, it, part)
		j, models := plans[i].job(name, "regret", rules, it, start, end)
		path, s, err := r.datasetShard(ctx, j, models)
		if err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		if err := traverse.CheckChipRegretReceipt(o.HandChipRegret, s); err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		if err := traverse.CheckMatchedHandReceipt(j, s); err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		if s.Roots != uint64(end-start) || len(s.RegretHandRoots) != 3 || len(s.RegretHandExamples) != 3 {
			return fmt.Errorf("%s: missing hand coverage receipt", name)
		}
		bands := RegretHandStats{[3]uint64(s.RegretHandRoots), [3]uint64(s.RegretHandReached), [3]uint64(s.RegretHandExamples)}
		if !bands.valid(s.Roots, s.Examples) || (s.LateRegret != nil) != o.PopulationLateCoverage {
			return fmt.Errorf("%s: invalid hand coverage", name)
		}
		if x := s.LateRegret; x != nil {
			if len(x.Attempted) != 2 || len(x.Reached) != 2 || len(x.Examples) != 2 {
				return fmt.Errorf("%s: missing targeted coverage receipt", name)
			}
			l := LateRegretStats{[2]uint64(x.Attempted), [2]uint64(x.Reached), [2]uint64(x.Examples)}
			if !l.valid(lateRegretQuota(start, end), bands.Roots[2], bands.Reached[2], bands.Examples[2]) {
				return fmt.Errorf("%s: invalid targeted coverage", name)
			}
		}
		receipts[index] = sealedShard{path, s}
		counts.Nodes.Add(s.Nodes)
		counts.Examples.Add(s.Examples)
		counts.Roots.Add(s.Roots)
		counts.Shards.Add(1)
		return nil
	})
	infer := window.End()
	pop.RegretInference = &infer
	pop.RegretSeconds = time.Since(t0).Seconds()
	if err != nil {
		return err
	}
	for i, c := range pop.Candidates {
		s := DatasetStage{Kind: "regret", Seconds: pop.RegretSeconds, RegretHands: &RegretHandStats{}}
		if o.HandChipRegret {
			s.ChipRegret = &ChipRegretStats{}
		} else {
			s.MatchedHand = &MatchedHandStats{Leaf: o.MatchedHandLeaf}
		}
		if o.PopulationLateCoverage {
			s.LateCoverage = &LateRegretStats{}
		}
		paths := make([]string, shards)
		for part := range shards {
			f := receipts[part*lines+i]
			paths[part] = f.path
			x := f.stats
			s.Nodes += x.Nodes
			s.Examples += x.Examples
			s.Roots += x.Roots
			if s.ChipRegret != nil {
				s.ChipRegret.Settled += x.ChipRegret.SettledLeaves
				s.ChipRegret.Aborted += x.ChipRegret.AbortedRoots
			} else {
				s.MatchedHand.merge(x.MatchedHand)
			}
			for k := range s.RegretHands.Roots {
				s.RegretHands.Roots[k] += x.RegretHandRoots[k]
				s.RegretHands.Reached[k] += x.RegretHandReached[k]
				s.RegretHands.Examples[k] += x.RegretHandExamples[k]
			}
			if s.LateCoverage != nil {
				for k := range s.LateCoverage.Attempted {
					s.LateCoverage.Attempted[k] += x.LateRegret.Attempted[k]
					s.LateCoverage.Reached[k] += x.LateRegret.Reached[k]
					s.LateCoverage.Examples[k] += x.LateRegret.Examples[k]
				}
			}
		}
		m := c.Member
		if !s.validFixedRegret(o, it) {
			return fmt.Errorf("%s: invalid hand-tree receipts or too many depth aborts", m.ID)
		}
		m.Stages = append(m.Stages, s)
		replay := append(slices.Clone(parents[i].Replay), PopulationReplay{it, s.Examples, paths})
		m.Replay = replay[max(0, len(replay)-terminalReplayWindow):]
		if s.MatchedHand != nil {
			log.Printf("%s matched %s: %d leaves, %d rollouts (%d nodes), %d Value calls, %d rows, %d depth aborts",
				m.ID, s.MatchedHand.Leaf, s.MatchedHand.Settled, s.MatchedHand.Rollouts, s.MatchedHand.TailNodes,
				s.MatchedHand.Values, s.Examples, s.MatchedHand.Aborted)
		} else {
			log.Printf("%s settled hand regret: %d/%d reached, %d leaves, %d examples, %d depth aborts", m.ID,
				s.RegretHands.Reached[0]+s.RegretHands.Reached[1]+s.RegretHands.Reached[2], s.Roots,
				s.ChipRegret.Settled, s.Examples, s.ChipRegret.Aborted)
		}
	}
	log.Printf("cohort hand regret %d: %d roots, %d nodes, %d rows, %.3fs, inference median batch %d",
		it, counts.Roots.Load(), counts.Nodes.Load(), counts.Examples.Load(), pop.RegretSeconds, infer.MedianRowBatch)
	return nil
}
