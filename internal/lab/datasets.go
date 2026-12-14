package lab

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"sync"
	"sync/atomic"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/types/known/anypb"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/traverse"
	"pokerlab/internal/wire"
)

type rootPlan struct {
	seed  uint64
	seat  int
	table [poker.Seats]*wire.Model
}

type teacherPlan struct {
	model  *wire.Model
	weight int
}

type datasetPlan struct {
	root                 func(int) rootPlan
	teachers             []teacherPlan
	strategyLabel        *wire.Model
	trainingOpponents    *trainingOpponentDraws
	wideRegretHands      bool
	lateRegretCoverage   bool
	exactBlindClock      bool
	commonRolloutRNG     bool
	fullTournamentRegret bool
	handChipRegret       bool
	matchedHandLeaf      string
	matchedRoster        []*wire.Model
	matchedHeroPolicy    *wire.Model
	bankedHands          []prefixBankSlot
	fullRegretLimits     cfr.FullRegretLimits
	// Optional admission order. The shard ID still determines its descriptor
	// and the order in which its Parquet is read.
	shardOrder []int
}

type DatasetStage struct {
	Kind               string               `json:"kind"`
	Roots              uint64               `json:"roots"`
	Nodes              uint64               `json:"nodes"`
	Examples           uint64               `json:"examples"`
	Seconds            float64              `json:"seconds"`
	Inference          neural.Workload      `json:"inference"`
	ReusedShards       uint64               `json:"reused_shards,omitempty"`
	ParallelRollouts   uint64               `json:"parallel_rollouts,omitempty"`
	ContinuationLeaves uint64               `json:"continuation_leaves,omitempty"`
	RegretHands        *RegretHandStats     `json:"regret_hand_bands,omitempty"`
	LateCoverage       *LateRegretStats     `json:"late_regret_coverage,omitempty"`
	CommonRolloutRNG   bool                 `json:"common_rollout_rng,omitempty"`
	FullRegret         *cfr.FullRegretStats `json:"full_tournament_regret,omitempty"`
	ChipRegret         *ChipRegretStats     `json:"hand_chip_regret,omitempty"`
	MatchedHand        *MatchedHandStats    `json:"matched_hand_regret,omitempty"`
}

type ChipRegretStats struct {
	Settled uint64 `json:"settled_leaves"`
	Aborted uint64 `json:"aborted_roots"`
}

func (s ChipRegretStats) valid(roots uint64, h *RegretHandStats) bool {
	n := h.Reached[0] + h.Reached[1] + h.Reached[2]
	return n <= roots && s.Aborted <= roots-n && s.Settled >= n
}

// Targeted starts only, ordered 3-max then HU. Ordinary late starts are
// already included in RegretHands and are not counted again here.
type LateRegretStats struct {
	Attempted [2]uint64 `json:"attempted_3max_hu"`
	Reached   [2]uint64 `json:"reached_3max_hu"`
	Examples  [2]uint64 `json:"examples_3max_hu"`
}

func lateRegretQuota(start, end int) (out [2]uint64) {
	for i := start; i < end; i++ {
		if k := cfr.LateRegretStratum(i).Band(); k >= 0 {
			out[k]++
		}
	}
	return
}

func (s *LateRegretStats) valid(want [2]uint64, lateRoots, lateReached, lateExamples uint64) bool {
	if s == nil || s.Attempted != want {
		return false
	}
	for i := range s.Attempted {
		if s.Reached[i] > s.Attempted[i] || s.Reached[i] == 0 && s.Examples[i] != 0 {
			return false
		}
	}
	return s.Attempted[0]+s.Attempted[1] <= lateRoots &&
		s.Reached[0]+s.Reached[1] <= lateReached &&
		s.Examples[0]+s.Examples[1] <= lateExamples
}

// Arrays are always ordered as hand 1, hands 2–9, then hands 10+.
type RegretHandStats struct {
	Roots    [3]uint64 `json:"roots"`
	Reached  [3]uint64 `json:"reached"`
	Examples [3]uint64 `json:"examples"`
}

func (s *RegretHandStats) valid(roots, examples uint64) bool {
	if s == nil {
		return false
	}
	for i := range s.Roots {
		if s.Reached[i] > s.Roots[i] || s.Reached[i] == 0 && s.Examples[i] != 0 {
			return false
		}
	}
	return s.Roots[0]+s.Roots[1]+s.Roots[2] == roots &&
		s.Examples[0]+s.Examples[1]+s.Examples[2] == examples
}

func uniformTable(m *wire.Model) [poker.Seats]*wire.Model { return [poker.Seats]*wire.Model{m, m, m} }

func (p datasetPlan) job(name, kind string, rules []byte, iteration, start, end int) (*wire.TraverseJob, map[string]*wire.Model) {
	j := &wire.TraverseJob{Shard: name, Kind: kind, RulesJson: rules, Iteration: int32(iteration),
		WideRegretHands: p.wideRegretHands, ExactBlindClock: p.exactBlindClock, LateRegretCoverage: p.lateRegretCoverage,
		CommonRolloutRng: p.commonRolloutRNG, FullTournamentRegret: p.fullTournamentRegret,
		HandChipRegret: p.handChipRegret, BankedHandRegret: p.bankedHands != nil,
		FullRegretMaxHands: int32(p.fullRegretLimits.Hands), FullRegretMaxActions: int32(p.fullRegretLimits.Actions)}
	models := make(map[string]*wire.Model)
	add := func(m *wire.Model) string {
		if m == nil {
			return ""
		}
		if _, ok := models[m.Id]; !ok {
			models[m.Id] = m
			j.Models = append(j.Models, &wire.Model{Id: m.Id, Head: m.Head, ProfileId: m.ProfileId, ExactBlindClock: m.ExactBlindClock,
				StableAdvantageInference: m.StableAdvantageInference})
		}
		return m.Id
	}
	j.MatchedHandLeaf = p.matchedHandLeaf
	j.MatchedHeroPolicyId = add(p.matchedHeroPolicy)
	for _, m := range p.matchedRoster {
		j.MatchedPolicyRoster = append(j.MatchedPolicyRoster, add(m))
	}
	j.StrategyLabelModelId = add(p.strategyLabel)
	for _, t := range p.teachers {
		j.Teachers = append(j.Teachers, &wire.TraverseTeacher{ModelId: add(t.model), Weight: int32(t.weight)})
	}
	for i := start; i < end; i++ {
		source := i
		if p.bankedHands != nil && p.bankedHands[i].Source >= 0 {
			source = p.bankedHands[i].Source
		}
		root := p.root(source)
		v := &wire.TraverseRoot{Seed: root.seed, Seat: int32(root.seat)}
		if p.bankedHands != nil {
			v.BankedHand = p.bankedHands[i].wire()
		}
		if p.lateRegretCoverage {
			v.LateCoverageMode = int32(cfr.LateRegretStratum(i))
		}
		if p.trainingOpponents != nil {
			v.TrainingOpponents = p.trainingOpponents.assign(root.seed, root.seat)
		}
		for seat, m := range root.table {
			if len(v.TrainingOpponents) != 0 && v.TrainingOpponents[seat] != "" {
				m = nil
			}
			v.ModelIds = append(v.ModelIds, add(m))
		}
		j.Roots = append(j.Roots, v)
	}
	return j, models
}

func (r *run) datasetShard(ctx context.Context, j *wire.TraverseJob, models map[string]*wire.Model) (string, *wire.TraverseCounts, error) {
	opt := r.options
	plan, err := opt.regretExecutionPlan(j)
	if err != nil {
		return "", nil, err
	}
	return artifactTask(ctx, r, j.Shard, "traverse", ".parquet", plan,
		func() *wire.TraverseCounts { return &wire.TraverseCounts{} },
		func(target taskTarget) (*wire.TraverseCounts, error) {
			if r.traverser != nil {
				return r.traverser.Collect(ctx, target.local, &r.budget, j, models, opt.ShardRetries)
			}
			var stats *wire.TraverseCounts
			err := cfr.WriteShard(ctx, target.local, &r.budget, func(emit func(cfr.Example) error) error {
				var err error
				var trees int
				if j.GetBankedHandRegret() {
					_, trees = opt.bankedTreeSchedule(int(j.GetIteration()))
				}
				stats, err = traverse.ExecuteScheduled(ctx, j, traverse.ApprovedPredictor(r.batcher, models),
					opt.rootWorkers(), opt.TraverseRolloutWorkers, trees, emit)
				return err
			})
			return stats, err
		})
}

// The bank and job descriptor do not change. The additional receipt binds
// a parallel generation to its scheduling mode: different microbatch shapes
// can round floating-point predictions differently.
func (o Options) regretExecutionPlan(j *wire.TraverseJob) (proto.Message, error) {
	shards, trees := o.bankedTreeSchedule(int(j.GetIteration()))
	if !j.GetBankedHandRegret() || trees == 0 {
		return j, nil // Preserve every pre-v18 plan hash.
	}
	data, err := (proto.MarshalOptions{Deterministic: true}).Marshal(j)
	if err != nil {
		return nil, err
	}
	return &anypb.Any{TypeUrl: fmt.Sprintf("pokerlab/banked-tree-schedule-v1/%d/%d", shards, trees), Value: data}, nil
}

func (r *run) shards(ctx context.Context, it int, stage, kind string, roots int, plan datasetPlan) ([]string, error) {
	return r.scopedShards(ctx, it, "", stage, kind, roots, plan)
}

func (r *run) scopedShards(ctx context.Context, it int, scope, stage, kind string, roots int, plan datasetPlan) ([]string, error) {
	plan.exactBlindClock = r.rules.ExactBlindClock
	profile, err := json.Marshal(r.rules)
	if err != nil {
		return nil, err
	}
	var counts cfr.Counters
	var parallelRollouts atomic.Uint64
	var handRoots, handReached, handExamples [3]atomic.Uint64
	var lateRoots, lateReached, lateExamples [2]atomic.Uint64
	var full cfr.FullRegretStats
	var fullMu sync.Mutex
	opt := r.options
	total := (roots + opt.ShardSize - 1) / opt.ShardSize
	if order := plan.shardOrder; order != nil {
		if len(order) != total {
			return nil, fmt.Errorf("invalid shard admission order length")
		}
		seen := make([]bool, total)
		for _, shard := range order {
			if shard < 0 || shard >= total || seen[shard] {
				return nil, fmt.Errorf("invalid shard admission index %d", shard)
			}
			seen[shard] = true
		}
	}
	r.monitor.Stage(it, stage, kind+" samples", "shards", total, &counts)
	log.Printf("%s %d started: %d shards (%s)", stage, it, total, opt.Traverser)
	t0 := time.Now()
	reusedAtStart := r.monitor.reusedTasks()
	window := r.batcher.StartWindowWithTimeline(opt.inferenceInterval())
	paths := make([]string, total)
	err = cfr.Parallel(ctx, total, opt.Workers, func(ctx context.Context, index int) error {
		shard := index
		if plan.shardOrder != nil {
			shard = plan.shardOrder[index]
		}
		name := fmt.Sprintf("%s-%04d-%05d", kind, it, shard)
		if scope != "" {
			name = scope + "-" + name
		}
		start, end := shard*opt.ShardSize, min(roots, (shard+1)*opt.ShardSize)
		j, models := plan.job(name, kind, profile, it, start, end)
		path, stats, err := r.datasetShard(ctx, j, models)
		if err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		if stats.GetRoots() != uint64(len(j.Roots)) || stats.GetCommonRolloutRng() != j.GetCommonRolloutRng() {
			return fmt.Errorf("%s: persisted completion does not match descriptor", name)
		}
		if completed, err := traverse.FullRegretReceipt(plan.fullTournamentRegret, stats); err != nil {
			return fmt.Errorf("%s: %w", name, err)
		} else if completed != nil {
			fullMu.Lock()
			full.Merge(*completed)
			fullMu.Unlock()
		}
		if plan.wideRegretHands {
			if len(stats.RegretHandRoots) != 3 || len(stats.RegretHandReached) != 3 || len(stats.RegretHandExamples) != 3 {
				return fmt.Errorf("%s: missing wide regret hand receipt", name)
			}
			got := RegretHandStats{[3]uint64(stats.RegretHandRoots), [3]uint64(stats.RegretHandReached), [3]uint64(stats.RegretHandExamples)}
			if !got.valid(stats.Roots, stats.Examples) {
				return fmt.Errorf("%s: invalid wide regret hand receipt", name)
			}
			if plan.lateRegretCoverage {
				x := stats.GetLateRegret()
				if len(x.GetAttempted()) != 2 || len(x.GetReached()) != 2 || len(x.GetExamples()) != 2 {
					return fmt.Errorf("%s: missing late stratum receipt", name)
				}
				l := LateRegretStats{[2]uint64(x.Attempted), [2]uint64(x.Reached), [2]uint64(x.Examples)}
				if !l.valid(lateRegretQuota(start, end), got.Roots[2], got.Reached[2], got.Examples[2]) {
					return fmt.Errorf("%s: invalid late stratum receipt", name)
				}
				for i := range l.Attempted {
					lateRoots[i].Add(l.Attempted[i])
					lateReached[i].Add(l.Reached[i])
					lateExamples[i].Add(l.Examples[i])
				}
			}
			for i := range got.Roots {
				handRoots[i].Add(got.Roots[i])
				handReached[i].Add(got.Reached[i])
				handExamples[i].Add(got.Examples[i])
			}
		}
		paths[shard] = path
		counts.Nodes.Add(stats.Nodes)
		counts.Roots.Add(stats.Roots)
		counts.Examples.Add(stats.Examples)
		counts.Games.Add(stats.Games)
		counts.Cuts.Add(stats.Cuts)
		parallelRollouts.Add(stats.ParallelRollouts)
		counts.Shards.Add(1)
		return nil
	})
	measurement := DatasetStage{Kind: kind, Roots: counts.Roots.Load(), Nodes: counts.Nodes.Load(),
		CommonRolloutRNG: plan.commonRolloutRNG,
		Examples:         counts.Examples.Load(), Seconds: time.Since(t0).Seconds(),
		ReusedShards: r.monitor.reusedTasks() - reusedAtStart, ParallelRollouts: parallelRollouts.Load(),
		ContinuationLeaves: counts.Cuts.Load(), Inference: window.End()}
	if plan.fullTournamentRegret {
		measurement.FullRegret = &full
		log.Printf("%s %d full tournament: %d depth-aborted roots, %d deals, terminal wins/losses %d/%d, label hand max %d, groups %v",
			stage, it, full.AbortedRoots, full.DealtHands, full.WinLeaves, full.LossLeaves, full.MaxLabelHand, full.ExamplesByHand)
		if err == nil && !acceptableFullRegretAborts(opt, full.AbortedRoots, uint64(roots)) {
			err = fmt.Errorf("full tournament guard aborted %d/%d roots; no fit will use this batch", full.AbortedRoots, roots)
		}
	}
	if plan.wideRegretHands {
		m := &RegretHandStats{}
		for i := range m.Roots {
			m.Roots[i], m.Reached[i], m.Examples[i] = handRoots[i].Load(), handReached[i].Load(), handExamples[i].Load()
		}
		measurement.RegretHands = m
		log.Printf("%s %d hands 1 / 2–9 / 10+: attempted %v, reached %v, examples %v", stage, it, m.Roots, m.Reached, m.Examples)
	}
	if plan.lateRegretCoverage {
		m := &LateRegretStats{}
		for i := range m.Attempted {
			m.Attempted[i], m.Reached[i], m.Examples[i] = lateRoots[i].Load(), lateReached[i].Load(), lateExamples[i].Load()
		}
		measurement.LateCoverage = m
		log.Printf("%s %d targeted late 3-max / HU: attempted %v, reached %v, examples %v",
			stage, it, m.Attempted, m.Reached, m.Examples)
	}
	log.Printf("%s %d: %d/%d roots, %d nodes, %d examples in %.3fs (%s)",
		stage, it, measurement.Roots, roots, measurement.Nodes, measurement.Examples, measurement.Seconds, opt.Traverser)
	if n := measurement.Inference; n.Queries > 0 {
		log.Printf("%s %d inference: %d versions, %d rows; batch for median query %d, peak %d; %.1f%% rows in batches >= %d",
			stage, it, len(n.Models), n.Queries, n.MedianRowBatch, n.PeakBatch,
			100*float64(n.LargeRows)/float64(n.Queries), neural.LargeBatchRows)
	}
	if measurement.ParallelRollouts > 0 {
		log.Printf("%s %d continuations in extra slots: %d", stage, it, measurement.ParallelRollouts)
	}
	// Benchmarks can report partial measurements. Training only publishes
	// them if the whole generation reaches its commit.
	r.datasetStages = append(r.datasetStages, measurement)
	return paths, err
}

func superviseTraverser(ctx context.Context, executable, address string, slots int) {
	for ctx.Err() == nil {
		cmd := ownedCommand(ctx, executable, "traverser", "--address", address, "--slots", fmt.Sprint(slots))
		cmd.Stderr, cmd.Stdout = log.Writer(), log.Writer()
		err := cmd.Start()
		if err == nil {
			log.Printf("traverser process: pid %d, %d slots", cmd.Process.Pid, slots)
			err = cmd.Wait()
		}
		if ctx.Err() != nil {
			return
		}
		log.Printf("traverser exited (%v); restarting", err)
		timer := time.NewTimer(350 * time.Millisecond)
		select {
		case <-timer.C:
		case <-ctx.Done():
			timer.Stop()
			return
		}
	}
}
