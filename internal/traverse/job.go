package traverse

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sync/atomic"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/poker"
	"pokerlab/internal/wire"
)

const MaxShardRoots = 4096
const MaxRootWorkers = 2048
const MaxRolloutWorkers = 2048
const MaxActiveRoots = 8192

// Execute uses exactly the same job format in inline and external mode.
// A leased job contains all seeds, roles and immutable source versions.
func Execute(ctx context.Context, j *wire.TraverseJob, predictor neural.Predictor, emit func(cfr.Example) error) (*wire.TraverseCounts, error) {
	return ExecuteParallel(ctx, j, predictor, 1, 0, emit)
}

func ExecuteParallel(ctx context.Context, j *wire.TraverseJob, predictor neural.Predictor, workers, rolloutWorkers int,
	emit func(cfr.Example) error,
) (*wire.TraverseCounts, error) {
	if j.Iteration < 1 || len(j.Roots) == 0 || len(j.Roots) > MaxShardRoots {
		return nil, fmt.Errorf("invalid traversal job %q", j.Shard)
	}
	if workers < 1 || workers > MaxRootWorkers {
		return nil, fmt.Errorf("invalid root worker count")
	}
	if rolloutWorkers < 0 || rolloutWorkers > MaxRolloutWorkers {
		return nil, fmt.Errorf("invalid rollout worker count")
	}
	var rules poker.Rules
	if err := json.Unmarshal(j.RulesJson, &rules); err != nil {
		return nil, err
	}
	if err := rules.Validate(); err != nil {
		return nil, err
	}
	if rules.ExactBlindClock != j.ExactBlindClock {
		return nil, fmt.Errorf("traversal descriptor disagrees with the blind clock schema")
	}
	models := make(map[string]*wire.Model)
	agents := map[string]cfr.Agent{"": cfr.Random}
	for _, m := range j.Models {
		if m.GetId() == "" || models[m.Id] != nil || m.Path != "" {
			return nil, fmt.Errorf("invalid model descriptor")
		}
		if m.StableAdvantageInference && m.Head != "advantage" {
			return nil, fmt.Errorf("stable Advantage inference requires an Advantage model")
		}
		models[m.Id] = m
		switch m.Head {
		case "advantage", "policy":
			agents[m.Id] = cfr.Network(predictor, m)
		case "value":
			if m.ExactBlindClock {
				return nil, fmt.Errorf("Value does not use obs-v2")
			}
		default:
			return nil, fmt.Errorf("invalid traversal model head %q", m.Head)
		}
	}
	var teachers []cfr.Snapshot
	for _, t := range j.Teachers {
		if a := agents[t.GetModelId()]; a == nil || t.GetWeight() <= 0 {
			return nil, fmt.Errorf("invalid averaging snapshot")
		} else {
			teachers = append(teachers, cfr.Snapshot{Agent: a, Weight: int(t.Weight)})
		}
	}
	var strategyLabel cfr.Agent
	if id := j.StrategyLabelModelId; id != "" {
		if j.Kind != "strategy" || j.ValueModelId != "" || models[id].GetHead() != "advantage" ||
			agents[id] == nil {
			return nil, fmt.Errorf("solo label requires a focal Strategy job and an approved Advantage teacher")
		}
		strategyLabel = agents[id]
	}
	var continuation cfr.Continuation
	if j.ValueModelId != "" {
		v := models[j.ValueModelId]
		m, err := cfr.BindBoundaryModel(predictor, v, v.GetProfileId())
		if err != nil {
			return nil, err
		}
		continuation = m.Continuation
	}
	var c cfr.Counters
	var handRoots, handReached, handExamples [3]atomic.Uint64
	var lateRoots, lateReached, lateExamples [2]atomic.Uint64
	if j.WideRegretHands && j.Kind != "regret" {
		return nil, fmt.Errorf("wide hand schedule is only valid for regret")
	}
	if j.LateRegretCoverage && (!j.WideRegretHands || continuation != nil || usesTrainingOpponents(j)) {
		return nil, fmt.Errorf("late coverage requires wide, frozen-network regret rollouts")
	}
	if j.CommonRolloutRng && (!j.WideRegretHands || continuation != nil || usesTrainingOpponents(j)) {
		return nil, fmt.Errorf("common action RNG requires wide, frozen-network regret rollouts")
	}
	if j.FullTournamentRegret && (j.Kind != "regret" || j.WideRegretHands || j.LateRegretCoverage ||
		j.CommonRolloutRng || continuation != nil || usesTrainingOpponents(j)) {
		return nil, fmt.Errorf("full tournament regret requires a frozen table without hand scheduling or cutoff rollouts")
	}
	if j.HandChipRegret && (!j.WideRegretHands || j.FullTournamentRegret || j.CommonRolloutRng ||
		continuation != nil || usesTrainingOpponents(j)) {
		return nil, fmt.Errorf("hand Chip EV requires a scheduled hand without a continuation")
	}
	matched, err := bindMatchedHand(j, rules, models, agents, predictor)
	if err != nil {
		return nil, err
	}
	limits := cfr.FullRegretLimits{Hands: int(j.FullRegretMaxHands), Actions: int(j.FullRegretMaxActions)}
	guarded := guardedFullRegret(j)
	if guarded && (!j.FullTournamentRegret || !limits.Valid()) {
		return nil, fmt.Errorf("invalid full tournament depth guards")
	}
	fork := terminalBranches(rootWorkersFor(j, workers))
	handFork := handBranches(rootWorkersFor(j, workers))
	rollouts := cfr.NewRolloutPool(rolloutWorkersFor(j, rolloutWorkers))
	var full cfr.FullRegretStats   // Full trees stream serially within a shard.
	var chip wire.ChipRegretCounts // One hand root per shard at a time.
	matchedCounts := &wire.MatchedHandCounts{Leaf: j.GetMatchedHandLeaf()}
	rootWork := func(ctx context.Context, i int, emit func(cfr.Example) error) error {
		root := j.Roots[i]
		if err := ctx.Err(); err != nil {
			return err
		}
		var table cfr.Table
		if len(root.GetModelIds()) != len(table) {
			return fmt.Errorf("invalid table at root %d", i)
		}
		seat, it := int(root.Seat), int(j.Iteration)
		late := cfr.LateRegretMode(root.LateCoverageMode)
		if late != cfr.OrdinaryRegret && (!j.LateRegretCoverage || late.Band() < 0) {
			return fmt.Errorf("invalid coverage stratum in root descriptor")
		}
		if seat < -1 || seat >= poker.Seats {
			return fmt.Errorf("invalid focal seat")
		}
		styles := root.GetTrainingOpponents()
		if len(styles) > 0 && (j.Kind != "regret" || continuation != nil || seat < 0 || len(styles) != len(table)) {
			return fmt.Errorf("training opponent styles require a regret rollout table")
		}
		for pos, id := range root.ModelIds {
			if len(styles) > 0 && styles[pos] != "" {
				if pos == seat || id != "" {
					return fmt.Errorf("training style cannot replace the focal seat or share a seat with a model")
				}
				if table[pos] = cfr.TrainingOpponent(styles[pos]); table[pos] == nil {
					return fmt.Errorf("unknown training opponent %q", styles[pos])
				}
				continue
			}
			if table[pos] = agents[id]; table[pos] == nil {
				return fmt.Errorf("unknown policy %q", id)
			}
			if continuation != nil && ProfileName(id) != models[j.ValueModelId].ProfileId {
				return fmt.Errorf("Value does not match root profile")
			}
		}
		var err error
		switch j.Kind {
		case "regret":
			if seat < 0 {
				return fmt.Errorf("regret root requires a focal seat")
			}
			if guarded {
				var result cfr.RootEstimate
				result, err = cfr.TerminalRegretRoot(ctx, rules, root.Seed, seat, it, table, limits, fork, &c, emit)
				if errors.Is(err, cfr.ErrFullRegretDepth) {
					full.AbortedRoots++
					err = nil
				} else if err == nil {
					full.Merge(*result.FullRegret)
				}
			} else if j.FullTournamentRegret {
				var result cfr.RootEstimate
				result, err = cfr.RegretRootScheduled(ctx, rules, root.Seed, seat, it, table, nil, nil,
					cfr.RegretSchedule{FullTournament: true}, &c, emit)
				if err == nil {
					full.Merge(*result.FullRegret)
				}
			} else if j.WideRegretHands {
				var rows uint64
				record := func(e cfr.Example) error { rows++; return emit(e) }
				schedule := cfr.RegretSchedule{Wide: true, LateMode: late, CommonRolloutRNG: j.CommonRolloutRng}
				var result cfr.RootEstimate
				if j.GetMatchedHandLeaf() != "" {
					var tail cfr.Counters
					leaf, bindErr := matched.evaluator(root, j, &tail, agents, models)
					if bindErr != nil {
						return bindErr
					}
					target := cfr.MatchedHandTarget(root.Seed, seat)
					result, err = cfr.HandRegretRoot(ctx, rules, root.Seed, seat, it, target, table, leaf, handFork, &c, record)
					if errors.Is(err, cfr.ErrFullRegretDepth) {
						matchedCounts.AbortedRoots++
						err = nil
					} else if err == nil {
						matchedCounts.SettledLeaves += result.SettledHands
						switch {
						case leaf == nil:
							matchedCounts.ChipLeaves += result.SettledHands
						case j.MatchedHandLeaf == cfr.MatchedRollout:
							matchedCounts.RolloutLeaves += tail.Cuts.Load()
							matchedCounts.RolloutNodes += tail.Nodes.Load()
							matchedCounts.ExactLeaves += result.SettledHands - tail.Cuts.Load()
						default:
							matchedCounts.ValueLeaves += tail.Cuts.Load()
							matchedCounts.ExactLeaves += result.SettledHands - tail.Cuts.Load()
						}
					}
				} else if j.HandChipRegret {
					result, err = cfr.HandChipRegretRoot(ctx, rules, root.Seed, seat, it, table, late, handFork, &c, record)
					if errors.Is(err, cfr.ErrFullRegretDepth) {
						chip.AbortedRoots++
						err = nil
					} else if err == nil {
						chip.SettledLeaves += result.SettledHands
					}
				} else {
					result, err = cfr.RegretRootScheduled(ctx, rules, root.Seed, seat, it, table, continuation, rollouts, schedule, &c, record)
				}
				if err == nil {
					band := cfr.RegretHandBand(result.TargetHand)
					handRoots[band].Add(1)
					if result.Reached {
						handReached[band].Add(1)
					}
					handExamples[band].Add(rows)
					if i := late.Band(); i >= 0 {
						lateRoots[i].Add(1)
						if result.Reached {
							lateReached[i].Add(1)
						}
						lateExamples[i].Add(rows)
					}
				}
			} else {
				_, err = cfr.RegretRootWithRollouts(ctx, rules, root.Seed, seat, it, table, continuation, rollouts, &c, emit)
			}
		case "strategy":
			if len(teachers) == 0 {
				return fmt.Errorf("strategy root requires averaging snapshots")
			}
			if strategyLabel != nil {
				if seat < 0 {
					return fmt.Errorf("solo label requires a focal seat")
				}
				err = cfr.RelabeledFocalStrategyRoot(ctx, rules, root.Seed, teachers, table, seat, strategyLabel, &c, emit)
			} else if seat < 0 {
				err = cfr.StrategyRoot(ctx, rules, root.Seed, teachers, &c, emit)
			} else {
				err = cfr.FocalStrategyRoot(ctx, rules, root.Seed, teachers, table, seat, &c, emit)
			}
		case "value":
			err = cfr.ValueRoot(ctx, rules, root.Seed, table, &c, func(s cfr.ValueSample) error { return emit(s.Example()) })
		default:
			return fmt.Errorf("unknown dataset kind %q", j.Kind)
		}
		if err != nil {
			return fmt.Errorf("root %d: %w", i, err)
		}
		c.Roots.Add(1)
		return nil
	}
	rootWorkers := rootWorkersFor(j, workers)
	if j.FullTournamentRegret || j.HandChipRegret || j.GetMatchedHandLeaf() != "" {
		rootWorkers = 1 // Parallelism in this shard is used by the top branches.
	}
	if err := orderedRoots(ctx, len(j.Roots), rootWorkers, rootWork, emit); err != nil {
		return nil, err
	}
	out := &wire.TraverseCounts{Nodes: c.Nodes.Load(), Examples: c.Examples.Load(), Roots: c.Roots.Load(),
		Games: c.Games.Load(), Cuts: c.Cuts.Load(), ParallelRollouts: rollouts.Started(), CommonRolloutRng: j.CommonRolloutRng}
	if j.WideRegretHands {
		for i := range handRoots {
			out.RegretHandRoots = append(out.RegretHandRoots, handRoots[i].Load())
			out.RegretHandReached = append(out.RegretHandReached, handReached[i].Load())
			out.RegretHandExamples = append(out.RegretHandExamples, handExamples[i].Load())
		}
	}
	if j.LateRegretCoverage {
		out.LateRegret = &wire.LateRegretCounts{}
		for i := range lateRoots {
			out.LateRegret.Attempted = append(out.LateRegret.Attempted, lateRoots[i].Load())
			out.LateRegret.Reached = append(out.LateRegret.Reached, lateReached[i].Load())
			out.LateRegret.Examples = append(out.LateRegret.Examples, lateExamples[i].Load())
		}
	}
	if j.FullTournamentRegret {
		out.FullRegret = &wire.FullRegretCounts{ExamplesByHandBand: full.ExamplesByHand[:], MaxLabelHand: full.MaxLabelHand,
			DealtHandVisits: full.DealtHands, WinLeaves: full.WinLeaves, LossLeaves: full.LossLeaves, AbortedRoots: full.AbortedRoots}
		if _, err := FullRegretReceipt(true, out); err != nil {
			return nil, err
		}
	}
	if j.HandChipRegret {
		out.ChipRegret = &chip
	}
	if j.GetMatchedHandLeaf() != "" {
		out.MatchedHand = matchedCounts
	}
	if err := CheckChipRegretReceipt(j.HandChipRegret, out); err != nil {
		return nil, err
	}
	if err := CheckMatchedHandReceipt(j, out); err != nil {
		return nil, err
	}
	return out, nil
}

func CheckChipRegretReceipt(expected bool, s *wire.TraverseCounts) error {
	x := s.GetChipRegret()
	if expected != (x != nil) {
		return fmt.Errorf("hand Chip-EV receipt does not match the job")
	}
	if !expected {
		return nil
	}
	if len(s.RegretHandReached) != 3 || s.GetFullRegret() != nil || s.Cuts != 0 || s.ParallelRollouts != 0 || s.CommonRolloutRng {
		return fmt.Errorf("hand Chip-EV receipt contains an incompatible continuation")
	}
	n := s.RegretHandReached[0] + s.RegretHandReached[1] + s.RegretHandReached[2]
	if n > s.Roots || x.AbortedRoots > s.Roots-n || x.SettledLeaves < n {
		return fmt.Errorf("invalid hand Chip-EV settlement receipt")
	}
	return nil
}

// FullRegretReceipt validates metadata both on the transport and when a
// completed shard is recovered from the ledger.
func FullRegretReceipt(expected bool, s *wire.TraverseCounts) (*cfr.FullRegretStats, error) {
	f := s.GetFullRegret()
	if (f != nil) != expected {
		return nil, fmt.Errorf("full tournament receipt does not match the job")
	}
	if f == nil {
		return nil, nil
	}
	if len(f.ExamplesByHandBand) != 3 || len(s.RegretHandRoots) != 0 || len(s.RegretHandReached) != 0 ||
		len(s.RegretHandExamples) != 0 || s.LateRegret != nil || s.CommonRolloutRng ||
		s.Cuts != 0 || s.ParallelRollouts != 0 {
		return nil, fmt.Errorf("full tournament receipt contains a hand schedule or a cutoff")
	}
	out := &cfr.FullRegretStats{ExamplesByHand: [3]uint64(f.ExamplesByHandBand), MaxLabelHand: f.MaxLabelHand,
		DealtHands: f.DealtHandVisits, WinLeaves: f.WinLeaves, LossLeaves: f.LossLeaves, AbortedRoots: f.AbortedRoots}
	if !out.Valid(s.Roots, s.Examples, s.Nodes) {
		return nil, fmt.Errorf("invalid full tournament receipt")
	}
	return out, nil
}

func usesTrainingOpponents(j *wire.TraverseJob) bool {
	for _, root := range j.GetRoots() {
		if len(root.GetTrainingOpponents()) != 0 {
			return true
		}
	}
	return false
}

func rolloutWorkersFor(j *wire.TraverseJob, workers int) int {
	if j.Kind != "regret" || j.ValueModelId != "" || j.FullTournamentRegret || j.HandChipRegret || j.GetMatchedHandLeaf() != "" {
		return 0
	}
	return workers
}

func rootWorkersFor(j *wire.TraverseJob, workers int) int {
	if guardedFullRegret(j) || j.HandChipRegret || j.GetMatchedHandLeaf() != "" {
		return min(poker.ActionCount, workers)
	}
	if j.FullTournamentRegret {
		// Release rows as soon as they are reduced instead of spooling an
		// entire tournament until it finishes. Shards still run in parallel.
		return 1
	}
	return min(len(j.Roots), workers)
}

func guardedFullRegret(j *wire.TraverseJob) bool {
	return j.GetFullRegretMaxHands() != 0 || j.GetFullRegretMaxActions() != 0
}

func ProfileName(modelID string) string {
	if modelID == "" {
		return "uniform-legal-v1"
	}
	return modelID
}

// ApprovedPredictor ignores every worker-supplied field except the ID. The
// API maps that ID to a file it already validated when it trained the model.
func ApprovedPredictor(p neural.Predictor, models map[string]*wire.Model) neural.PredictFunc {
	return func(ctx context.Context, m *wire.Model, observation []byte) (neural.Vector, error) {
		model := models[m.GetId()]
		if model == nil {
			return neural.Vector{}, fmt.Errorf("model %q is not part of the active lease", m.GetId())
		}
		return p.Predict(ctx, model, observation)
	}
}
