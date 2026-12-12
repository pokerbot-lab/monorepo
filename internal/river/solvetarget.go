package river

import (
	"context"
	"fmt"

	"pokerlab/internal/cfr"
	"pokerlab/internal/poker"
)

// riverRoot prepares a live HU river decision: the public tree, the sampled
// hand set (the acting hand is always present), the opponent range implied by
// the observed action history, and the legal action mask. Both the CFR target
// and the on-policy evaluator start from these.
func (r *Resolver) riverRoot(ctx context.Context, state poker.State, blueprint cfr.Agent) ([]hand, int, [2][]float64, uint8, bool, error) {
	if !state.IsHeadsUpRiver() || blueprint == nil {
		return nil, -1, [2][]float64{}, 0, false, nil
	}
	view, err := state.RiverPublic()
	if err != nil {
		return nil, -1, [2][]float64{}, 0, false, nil
	}
	actions := evidence(view.Prefix, 0)
	if len(actions) == 0 {
		return nil, -1, [2][]float64{}, 0, false, nil
	}
	hero := state.OwnHole()
	if hero[0] > hero[1] {
		hero[0], hero[1] = hero[1], hero[0]
	}
	all := handsOn(view.Board)
	heroIndex := -1
	for i, h := range all {
		if h.cards == hero {
			heroIndex = i
			break
		}
	}
	if heroIndex < 0 {
		return nil, -1, [2][]float64{}, 0, false, fmt.Errorf("acting hand is not on the river board")
	}
	hands := all
	if r.cfg.Hands > 0 && len(all) > r.cfg.Hands {
		keep := r.cfg.Hands - 1
		stride := len(all) / keep
		sample := make([]hand, 0, r.cfg.Hands)
		sample = append(sample, all[heroIndex])
		for i := 0; i < len(all) && len(sample) < r.cfg.Hands; i += stride {
			if i == heroIndex {
				continue
			}
			sample = append(sample, all[i])
		}
		hands = sample
		heroIndex = 0
	}
	if len(hands)*len(actions) > r.cfg.MaxLikelihood {
		return nil, -1, [2][]float64{}, 0, false, nil
	}
	_, mask := state.Grid()
	if mask == 0 {
		return nil, -1, [2][]float64{}, 0, false, nil
	}
	reach, err := likelihood(ctx, blueprint, nil, hands, actions, r.cfg.Workers)
	if err != nil {
		if err == errEmptyReach {
			return nil, -1, [2][]float64{}, 0, false, nil
		}
		return nil, -1, [2][]float64{}, 0, false, err
	}
	return hands, heroIndex, reach, mask, true, nil
}

// SolveTarget resolves one live HU river decision into a training target: the
// solved action values of the acting hand, smeared by tau. The blueprint is the
// policy whose action history shapes the opponent range.
func (r *Resolver) SolveTarget(ctx context.Context, state poker.State, blueprint cfr.Agent, tau float64) ([poker.ActionCount]float64, bool, error) {
	var out [poker.ActionCount]float64
	hands, heroIndex, reach, mask, ok, err := r.riverRoot(ctx, state, blueprint)
	if err != nil || !ok {
		return out, false, err
	}
	view, err := state.RiverPublic()
	if err != nil {
		return out, false, nil
	}
	tree, err := view.Tree(r.cfg.MaxNodes)
	if err != nil {
		return out, false, nil
	}
	_, values, err := solveWithValues(ctx, tree, hands, reach, r.cfg.Iterations)
	if err != nil {
		return out, false, err
	}
	return TargetFromValues(values, heroIndex, len(hands), mask, tau), true, nil
}

// SolveValues returns the solved root action values of the acting hand in
// centered stack-share units. This is the quantity an R-NaD target needs: Q[a]
// is what the action is worth, not the probability the solver plays it. Feeding
// log-probabilities where the traversal expects utilities mixes two scales and
// destroys the advantage signal.
func (r *Resolver) SolveValues(ctx context.Context, state poker.State, blueprint cfr.Agent) ([poker.ActionCount]float64, bool, error) {
	var out [poker.ActionCount]float64
	hands, heroIndex, reach, _, ok, err := r.riverRoot(ctx, state, blueprint)
	if err != nil || !ok {
		return out, false, err
	}
	view, err := state.RiverPublic()
	if err != nil {
		return out, false, nil
	}
	tree, err := view.Tree(r.cfg.MaxNodes)
	if err != nil {
		return out, false, nil
	}
	_, values, err := solveWithValues(ctx, tree, hands, reach, r.cfg.Iterations)
	if err != nil {
		return out, false, err
	}
	n := len(hands)
	for a := 0; a < poker.ActionCount; a++ {
		out[a] = values[a*n+heroIndex]
	}
	return out, true, nil
}
