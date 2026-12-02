package vr

import (
	"context"
	"errors"
	"fmt"

	"pokerlab/internal/poker"
	"pokerlab/internal/wire"
)

var ErrHandLimit = errors.New("VR hand exceeded its decision limit")

// Model callbacks cannot see a simulator State, random seed, undisclosed
// board or cards belonging to any other seat.
type Policy func(context.Context, *wire.Observation) (Distribution, error)
type Advantage func(context.Context, *wire.Observation) (Values, error)
type Baseline func(context.Context, poker.BaselineView) (Values, error)

func PredictivePolicy(cumulative, instant Advantage, iteration int, alpha float64) Policy {
	return func(ctx context.Context, obs *wire.Observation) (Distribution, error) {
		if cumulative == nil || instant == nil || obs.GetLegal() == 0 || obs.GetLegal() > uint32(actionMask) {
			return Distribution{}, fmt.Errorf("predictive policy requires both advantage heads")
		}
		r, err := cumulative(ctx, obs)
		if err != nil {
			return Distribution{}, err
		}
		prediction, err := instant(ctx, obs)
		if err != nil {
			return Distribution{}, err
		}
		mask := uint8(obs.GetLegal())
		scores, err := CumulativeTarget(r, prediction, mask, iteration, alpha)
		if err != nil {
			return Distribution{}, err
		}
		return RegretMatching(scores, mask)
	}
}

type Start struct {
	Boundary  poker.HandBoundary
	Traverser int
}

type AdvantageSample struct {
	Observation *wire.Observation
	Target      Values
}

type StrategySample struct {
	Observation *wire.Observation
	Policy      Distribution
	Iteration   int
}

type CriticSample struct {
	Current   poker.BaselineView
	Action    int
	Reward    float64
	Done      bool
	Next      poker.BaselineView
	NextActor *wire.Observation // The next actor's own view for σ; not an input to Q.
}

type Episode struct {
	Advantage []AdvantageSample
	Strategy  []StrategySample
	Critic    []CriticSample
	Payoff    [poker.Seats]float64
	Aborted   bool // Set only by collection, with no training rows or payoff.
}

type step struct {
	actor, action int
	observation   *wire.Observation
	critic        poker.BaselineView
	q             Values
	sigma, xi     Distribution
}

// SampleEpisode explores one trajectory with epsilon mixing only when the
// designated traverser acts. It returns no rows on cancellation or failure.
func SampleEpisode(ctx context.Context, rules poker.Rules, start Start, seed uint64, iteration, maxDecisions int,
	epsilon float64, policy Policy, baseline Baseline,
) (Episode, error) {
	if iteration < 1 || maxDecisions < 1 || !finite(epsilon) || epsilon <= 0 || epsilon > 1 || policy == nil {
		return Episode{}, fmt.Errorf("invalid VR episode settings")
	}
	if err := ctx.Err(); err != nil {
		return Episode{}, err
	}
	state, err := start.Boundary.Redeal(rules, start.Traverser, poker.Seed(seed, 1))
	if err != nil {
		return Episode{}, err
	}
	rng := poker.RNG(poker.Seed(seed, 2))
	steps := make([]step, 0, min(32, maxDecisions))
	for !state.Terminal() {
		if err := ctx.Err(); err != nil {
			return Episode{}, err
		}
		if len(steps) >= maxDecisions {
			return Episode{}, ErrHandLimit
		}
		grid, legal := state.Grid()
		s := step{actor: state.Actor, observation: state.Observation()}
		s.sigma, err = policy(ctx, s.observation)
		if err != nil {
			return Episode{}, err
		}
		if err := checkDistribution(s.sigma, legal); err != nil {
			return Episode{}, err
		}
		s.xi = s.sigma
		if s.actor == start.Traverser {
			s.xi = behavior(s.sigma, legal, epsilon)
		}
		var ok bool
		if s.critic, ok = state.BaselineObservation(start.Traverser); !ok {
			return Episode{}, fmt.Errorf("traverser has no baseline view")
		}
		if baseline != nil {
			s.q, err = baseline(ctx, s.critic)
			if err != nil {
				return Episode{}, err
			}
			if err := checkValues(s.q, legal); err != nil {
				return Episode{}, err
			}
		}
		s.action = sample(s.xi, rng.Float64())
		state, err = state.NextInHand(grid[s.action])
		if err != nil {
			return Episode{}, err
		}
		steps = append(steps, s)
	}
	payoff, err := handPayoff(state, start.Boundary, rules.TotalChips())
	if err != nil {
		return Episode{}, err
	}
	out := Episode{Payoff: payoff, Critic: make([]CriticSample, len(steps))}
	child := payoff[start.Traverser]
	for i := len(steps) - 1; i >= 0; i-- {
		if err := ctx.Err(); err != nil {
			return Episode{}, err
		}
		s := steps[i]
		mask := uint8(s.observation.Legal)
		q, mean, err := CorrectedValues(s.q, s.sigma, s.xi, mask, s.action, child)
		if err != nil {
			return Episode{}, err
		}
		if s.actor == start.Traverser {
			for a := range q {
				if mask&(1<<a) != 0 {
					q[a] -= mean
				}
			}
			if err := checkValues(q, mask); err != nil {
				return Episode{}, err
			}
			out.Advantage = append(out.Advantage, AdvantageSample{s.observation, q})
		}
		child = mean
	}
	// Target calculation runs backward; durable training rows follow play.
	for i, j := 0, len(out.Advantage)-1; i < j; i, j = i+1, j-1 {
		out.Advantage[i], out.Advantage[j] = out.Advantage[j], out.Advantage[i]
	}
	for i, s := range steps {
		if s.actor != start.Traverser {
			out.Strategy = append(out.Strategy, StrategySample{s.observation, s.sigma, iteration})
		}
		t := CriticSample{Current: s.critic, Action: s.action}
		if i+1 == len(steps) {
			t.Done, t.Reward = true, payoff[start.Traverser]
		} else {
			t.Next, t.NextActor = steps[i+1].critic, steps[i+1].observation
		}
		out.Critic[i] = t
	}
	if err := ctx.Err(); err != nil {
		return Episode{}, err
	}
	return out, nil
}

func handPayoff(leaf poker.State, b poker.HandBoundary, total int) (out [poker.Seats]float64, err error) {
	if !leaf.Terminal() || leaf.Hand != b.Hand || leaf.Pot() != 0 || total < 1 {
		return out, fmt.Errorf("reward requires the originally scheduled hand to be settled")
	}
	var before, after int
	for i, p := range leaf.Players {
		if p.Stack < 0 || b.Stacks[i] == 0 && p.Stack != 0 {
			return [poker.Seats]float64{}, fmt.Errorf("invalid settled stack")
		}
		before += b.Stacks[i]
		after += p.Stack
		out[i] = float64(p.Stack-b.Stacks[i]) / float64(total)
	}
	if before != total || after != total {
		return [poker.Seats]float64{}, fmt.Errorf("chips not conserved in VR hand: %d → %d, expected %d", before, after, total)
	}
	return out, nil
}
