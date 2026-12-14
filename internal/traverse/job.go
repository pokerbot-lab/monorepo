package traverse

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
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
	return ExecuteScheduled(ctx, j, predictor, workers, rolloutWorkers, 0, emit)
}

// ExecuteScheduled optionally spends a banked lease's concurrency on
// independent trees instead of on branches of one tree at a time.
func ExecuteScheduled(ctx context.Context, j *wire.TraverseJob, predictor neural.Predictor, workers, rolloutWorkers, bankedTrees int,
	emit func(cfr.Example) error,
) (*wire.TraverseCounts, error) {
	if j.Iteration < 1 || len(j.Roots) == 0 || len(j.Roots) > MaxShardRoots || len(j.ProtoReflect().GetUnknown()) != 0 {
		return nil, fmt.Errorf("invalid traversal job %q", j.Shard)
	}
	if workers < 1 || workers > MaxRootWorkers {
		return nil, fmt.Errorf("invalid root worker count")
	}
	if rolloutWorkers < 0 || rolloutWorkers > MaxRolloutWorkers {
		return nil, fmt.Errorf("invalid rollout worker count")
	}
	if bankedTrees < 0 || bankedTrees > MaxRootWorkers || bankedTrees != 0 && (!j.BankedHandRegret || rolloutWorkers != 0) {
		return nil, fmt.Errorf("invalid banked tree worker count")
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
		if j.Kind != "strategy" || models[id].GetHead() != "advantage" ||
			agents[id] == nil {
			return nil, fmt.Errorf("solo label requires a focal Strategy job and an approved Advantage teacher")
		}
		strategyLabel = agents[id]
	}
	var c cfr.Counters
	var handRoots, handReached, handExamples [3]atomic.Uint64
	var lateRoots, lateReached, lateExamples [2]atomic.Uint64
	if j.WideRegretHands && j.Kind != "regret" {
		return nil, fmt.Errorf("wide hand schedule is only valid for regret")
	}
	if j.LateRegretCoverage && (!j.WideRegretHands || usesTrainingOpponents(j)) {
		return nil, fmt.Errorf("late coverage requires wide, frozen-network regret rollouts")
	}
	if j.CommonRolloutRng && (!j.WideRegretHands || usesTrainingOpponents(j)) {
		return nil, fmt.Errorf("common action RNG requires wide, frozen-network regret rollouts")
	}
	if j.FullTournamentRegret && (j.Kind != "regret" || j.WideRegretHands || j.LateRegretCoverage ||
		j.CommonRolloutRng || usesTrainingOpponents(j)) {
		return nil, fmt.Errorf("full tournament regret requires a frozen table without hand scheduling or cutoff rollouts")
	}
	if j.HandChipRegret && (!j.WideRegretHands || j.FullTournamentRegret || j.CommonRolloutRng ||
		usesTrainingOpponents(j)) {
		return nil, fmt.Errorf("hand Chip EV requires a scheduled hand without a continuation")
	}
	matched, err := bindMatchedHand(j, models)
	if err != nil {
		return nil, err
	}
	if j.BankedHandRegret && (j.MatchedHandLeaf != cfr.MatchedChip || j.Iteration > 1 && !matched.directAdvantage) {
		return nil, fmt.Errorf("banked hands require direct Advantage Chip EV")
	}
	var bankTargets, bankDecisionPlayers []uint32
	if j.BankedHandRegret {
		bankTargets = make([]uint32, len(j.Roots))
		bankDecisionPlayers = make([]uint32, len(j.Roots))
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
	var actionCounts cfr.TraversalActions
	var matchedMu sync.Mutex // Parallel banked trees merge only after their walk.
	rootWork := func(ctx context.Context, i int, emit func(cfr.Example) error) error {
		root := j.Roots[i]
		if (root.GetBankedHand() != nil) != j.BankedHandRegret {
			return fmt.Errorf("inconsistent banked hand slot")
		}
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
		if len(styles) > 0 && (j.Kind != "regret" || seat < 0 || len(styles) != len(table)) {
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
		}
		var err error
		var depthDiscard bool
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
					if err := matched.validateRoot(root, j, models); err != nil {
						return err
					}
					var sampled cfr.TraversalActions
					if j.BankedHandRegret {
						b, allocated, decodeErr := bankedBoundary(root)
						if decodeErr != nil {
							return decodeErr
						}
						bankTargets[i] = uint32(b.Hand)
						result.TargetHand = b.Hand
						if allocated {
							if bankedTrees != 0 {
								var local cfr.Counters
								result, err = cfr.BankedHandRegretRoot(ctx, rules, b, root.Seed, seat, it, table, nil, &local, &sampled.TreeOpponents, record)
								c.Nodes.Add(local.Nodes.Load())
								if err == nil {
									c.Examples.Add(local.Examples.Load())
								}
							} else {
								result, err = cfr.BankedHandRegretRoot(ctx, rules, b, root.Seed, seat, it, table, handFork, &c, &sampled.TreeOpponents, record)
							}
							if err == nil && rows > 0 {
								bankDecisionPlayers[i] = uint32(b.Active())
							}
						}
					} else {
						target := cfr.MatchedHandTarget(root.Seed, seat)
						result, err = cfr.HandRegretRootObserved(ctx, rules, root.Seed, seat, it, target, table, handFork, &c, &sampled, record)
					}
					matchedMu.Lock()
					if errors.Is(err, cfr.ErrFullRegretDepth) {
						matchedCounts.AbortedRoots++
						if bankedTrees != 0 {
							depthDiscard, rows = true, 0
						}
						err = nil
					} else if err == nil {
						matchedCounts.SettledLeaves += result.SettledHands
						matchedCounts.ChipLeaves += result.SettledHands
						actionCounts.PrefixHero.Merge(&sampled.PrefixHero)
						actionCounts.PrefixOpponents.Merge(&sampled.PrefixOpponents)
						actionCounts.TreeOpponents.Merge(&sampled.TreeOpponents)
					}
					matchedMu.Unlock()
				} else if j.HandChipRegret {
					result, err = cfr.HandChipRegretRoot(ctx, rules, root.Seed, seat, it, table, late, handFork, &c, record)
					if errors.Is(err, cfr.ErrFullRegretDepth) {
						chip.AbortedRoots++
						err = nil
					} else if err == nil {
						chip.SettledLeaves += result.SettledHands
					}
				} else {
					result, err = cfr.RegretRootScheduled(ctx, rules, root.Seed, seat, it, table, nil, rollouts, schedule, &c, record)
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
				_, err = cfr.RegretRootWithRollouts(ctx, rules, root.Seed, seat, it, table, nil, rollouts, &c, emit)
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
		default:
			return fmt.Errorf("unknown dataset kind %q", j.Kind)
		}
		if err != nil {
			return fmt.Errorf("root %d: %w", i, err)
		}
		c.Roots.Add(1)
		if depthDiscard {
			return cfr.ErrFullRegretDepth // Receipted above; merger discards any staged rows.
		}
		return nil
	}
	rootWorkers := rootWorkersFor(j, workers)
	if j.FullTournamentRegret || j.HandChipRegret || j.GetMatchedHandLeaf() != "" {
		rootWorkers = 1 // Parallelism in this shard is used by the top branches.
	}
	if bankedTrees != 0 {
		err = orderedBankedTrees(ctx, len(j.Roots), min(len(j.Roots), bankedTrees), rootWork, emit)
	} else {
		err = orderedRoots(ctx, len(j.Roots), rootWorkers, rootWork, emit)
	}
	if err != nil {
		return nil, err
	}
	out := &wire.TraverseCounts{Nodes: c.Nodes.Load(), Examples: c.Examples.Load(), Roots: c.Roots.Load(),
		Games: c.Games.Load(), Cuts: c.Cuts.Load(), ParallelRollouts: rollouts.Started(), CommonRolloutRng: j.CommonRolloutRng,
		BankedTargets: bankTargets, BankedDecisionPlayers: bankDecisionPlayers}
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
		out.TraversalActions = &wire.TraversalActionCounts{PrefixHero: actionCounts.PrefixHero.Flatten(),
			PrefixOpponents: actionCounts.PrefixOpponents.Flatten(), TreeOpponents: actionCounts.TreeOpponents.Flatten()}
	}
	if err := CheckChipRegretReceipt(j.HandChipRegret, out); err != nil {
		return nil, err
	}
	if err := CheckMatchedHandReceipt(j, out); err != nil {
		return nil, err
	}
	if err := CheckBankedHandReceipt(j, out); err != nil {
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
	if j.Kind != "regret" || j.FullTournamentRegret || j.HandChipRegret || j.GetMatchedHandLeaf() != "" {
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
