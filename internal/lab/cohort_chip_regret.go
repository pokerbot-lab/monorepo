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
		if o.MatchedHandLeaf != "" && it > 1 {
			plan.matchedRoster, plan.matchedHeroPolicy = roster, parent.playModel()
		}
		plans[i] = plan
	}
	if o.PrefixBank {
		bank, err := r.collectPrefixBank(ctx, it, plans, rules)
		if err != nil {
			return err
		}
		for i := range plans {
			plans[i].bankedHands = bank.Slots[i]
		}
		pop.PrefixBank = &bank.Report
	}
	jobAt := func(index int) (*wire.TraverseJob, map[string]*wire.Model) {
		i, part := index%lines, index/lines
		start, end := part*o.ShardSize, min(o.Roots, (part+1)*o.ShardSize)
		name := fmt.Sprintf("%s-regret-%04d-%05d", pop.Candidates[i].Member.ID, it, part)
		return plans[i].job(name, "regret", rules, it, start, end)
	}
	if o.PrefixBank && r.store != nil {
		saved, err := r.store.RegretPlanHashes(ctx, it)
		if err != nil {
			return err
		}
		if err := o.verifyTreeSchedule(it, saved, len(receipts), jobAt); err != nil {
			return err
		}
	}
	counts := &cfr.Counters{}
	shardWorkers, treesPerShard := o.bankedTreeSchedule(it)
	if o.MatchedHandLeaf != "" {
		detail := "frozen lines, " + o.MatchedHandLeaf + " hand leaves"
		if treesPerShard > 0 {
			pop.RegretTreeSlots = shardWorkers * treesPerShard
			detail = fmt.Sprintf("%s, %d concurrent shards × %d trees", detail, shardWorkers, treesPerShard)
			log.Printf("G%d banked regret: %d concurrent tree slots (%d shards × %d trees, serial branches)",
				it, pop.RegretTreeSlots, shardWorkers, treesPerShard)
		}
		r.monitor.Stage(it, "cohort-matched-regret", detail, "shards", len(receipts), counts)
	} else {
		r.monitor.Stage(it, "cohort-chip-regret", "frozen lines, hand Chip EV", "shards", len(receipts), counts)
	}
	t0 := time.Now()
	reusedAtStart := r.monitor.reusedTasks()
	window := r.batcher.StartWindowWithTimeline(o.inferenceInterval())
	err = cfr.Parallel(ctx, len(receipts), shardWorkers, func(ctx context.Context, index int) error {
		j, models := jobAt(index)
		name := j.Shard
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
		if err := traverse.CheckBankedHandReceipt(j, s); err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		if s.Roots != uint64(len(j.Roots)) || len(s.RegretHandRoots) != 3 || len(s.RegretHandExamples) != 3 {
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
			start := (index / lines) * o.ShardSize
			end := start + len(j.Roots)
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
			if pop.PrefixBank != nil {
				for k, n := range x.BankedDecisionPlayers {
					if n != 0 {
						hand := x.BankedTargets[k]
						pop.PrefixBank.Lines[i].Bins[hand-1].DecisionTrees[n-2]++
					}
				}
			}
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
			log.Printf("%s Chip EV: %d leaves, %d rows, %d depth aborts",
				m.ID, s.MatchedHand.Settled, s.Examples, s.MatchedHand.Aborted)
		} else {
			log.Printf("%s settled hand regret: %d/%d reached, %d leaves, %d examples, %d depth aborts", m.ID,
				s.RegretHands.Reached[0]+s.RegretHands.Reached[1]+s.RegretHands.Reached[2], s.Roots,
				s.ChipRegret.Settled, s.Examples, s.ChipRegret.Aborted)
		}
	}
	log.Printf("cohort hand regret %d: %d roots, %d nodes, %d rows, %.3fs, inference median batch %d",
		it, counts.Roots.Load(), counts.Nodes.Load(), counts.Examples.Load(), pop.RegretSeconds, infer.MedianRowBatch)
	if b := pop.PrefixBank; b != nil {
		var late [2]int
		for _, line := range b.Lines {
			for i := range line.Bins {
				bin := &line.Bins[i]
				bin.Shortfall = bin.Quota - bin.DecisionTrees[0] - bin.DecisionTrees[1]
				bin.ThreeMaxShortfall = max(0, bin.ThreeMaxTarget-bin.DecisionTrees[1])
				if bin.Hand > 10 {
					for k, n := range bin.DecisionTrees {
						late[k] += n
					}
				}
			}
		}
		if r.monitor.reusedTasks() == reusedAtStart {
			seconds := b.PrefixSeconds + b.SelectionSeconds + pop.RegretSeconds
			for k, n := range late {
				b.LateTreesPerMinute[k] = 60 * float64(n) / seconds
			}
			log.Printf("G%d 11+ banked trees: HU %d, 3-Max %d (%.1f / %.1f per minute end-to-end)",
				it, late[0], late[1], b.LateTreesPerMinute[0], b.LateTreesPerMinute[1])
		}
		if !validPrefixBankReport(b, o, true) {
			return fmt.Errorf("invalid final prefix bank coverage")
		}
	}
	if r.monitor.coverage != nil {
		scan, cancel := context.WithTimeout(ctx, 90*time.Second)
		ready, err := r.monitor.coverage.collect(scan, o, r.objects, it)
		cancel()
		if err != nil || !ready {
			log.Printf("G%d traversal coverage unavailable (training receipts are unchanged): %v", it, err)
		}
	}
	return nil
}

func (o Options) verifyTreeSchedule(it int, saved map[string]string, jobs int, jobAt func(int) (*wire.TraverseJob, map[string]*wire.Model)) error {
	left := len(saved)
	for i := 0; i < jobs && left > 0; i++ {
		j, _ := jobAt(i)
		want, ok := saved[j.Shard]
		if !ok {
			continue
		}
		plan, err := o.regretExecutionPlan(j)
		if err != nil {
			return err
		}
		got, err := artifactPlanID(plan)
		if err != nil {
			return err
		}
		if got != want {
			return fmt.Errorf("G%d already has regret tasks with another plan; keep the original tree scheduling flags for G%d or activate the change in a later generation", it, it)
		}
		left--
	}
	if left != 0 {
		return fmt.Errorf("G%d has %d regret tasks outside its planned shard set", it, left)
	}
	return nil
}
