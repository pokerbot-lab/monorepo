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
type SeatPolicy func(context.Context, uint8, *wire.Observation) (Distribution, error)
type LeagueBaseline func(context.Context, int32, poker.BaselineView) (Values, error)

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
	Roster    Roster `json:",omitzero"`
}

// Zero identifies an eliminated seat. 1..3 are the learners and 4..5 are
// immutable opponents. The wire code uses three bits per relative seat.
type Roster [poker.Seats]uint8

func (r Roster) Pack(beneficiary int) (out int32) {
	for i := range poker.Seats {
		out |= int32(r[(beneficiary+i)%poker.Seats]) << (3 * i)
	}
	return
}

func (s Start) validRoster() bool {
	if s.Traverser < 0 || s.Traverser >= poker.Seats || s.Roster[s.Traverser] == 0 || s.Roster[s.Traverser] > 3 {
		return false
	}
	var mask uint8
	for seat, id := range s.Roster {
		if id > 5 || (id == 0) != (s.Boundary.Stacks[seat] == 0) || id > 0 && mask&(1<<id) != 0 {
			return false
		}
		mask |= 1 << id
	}
	return mask&(1<<4) == 0 || mask&(1<<5) == 0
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
	ExactTerminal  int
	ExactOpenShove int
	Advantage      []AdvantageSample
	Strategy       []StrategySample
	Critic         []CriticSample
	Payoff         [poker.Seats]float64
	Aborted        bool // Set only by collection, with no training rows or payoff.
}

type step struct {
	actor, action int
	observation   *wire.Observation
	critic        poker.BaselineView
	q             Values
	sigma, xi     Distribution
	exact         *Values
}

// SampleEpisode explores one trajectory with epsilon mixing only when the
// designated traverser acts. It returns no rows on cancellation or failure.
func SampleEpisode(ctx context.Context, rules poker.Rules, start Start, seed uint64, iteration, maxDecisions int,
	epsilon float64, policy Policy, baseline Baseline,
) (Episode, error) {
	return sampleEpisode(ctx, rules, start, seed, iteration, maxDecisions, epsilon, policy, baseline, nil, nil, 0, false, false)
}

func sampleEpisode(ctx context.Context, rules poker.Rules, start Start, seed uint64, iteration, maxDecisions int,
	epsilon float64, policy Policy, baseline Baseline, league SeatPolicy, critic LeagueBaseline, importanceCap float64, exactTerminal, exactOpenShove bool,
) (Episode, error) {
	if iteration < 1 || maxDecisions < 1 || !finite(epsilon) || epsilon <= 0 || epsilon > 1 ||
		!finite(importanceCap) || (importanceCap != 0 && importanceCap < 1) ||
		(policy == nil && (league == nil || critic == nil)) {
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
		if league != nil {
			s.sigma, err = league(ctx, start.Roster[state.Actor], s.observation)
		} else {
			s.sigma, err = policy(ctx, s.observation)
		}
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
		if baseline != nil || critic != nil {
			if critic != nil {
				s.q, err = critic(ctx, start.Roster.Pack(start.Traverser), s.critic)
			} else {
				s.q, err = baseline(ctx, s.critic)
			}
			if err != nil {
				return Episode{}, err
			}
			if err := checkValues(s.q, legal); err != nil {
				return Episode{}, err
			}
		}
		s.action = sample(s.xi, rng.Float64())
		if exactTerminal && s.actor == start.Traverser && start.Boundary.Active() == 2 && state.Street == 3 && legal == 3 && state.ToCall() > 0 {
			s.exact, err = exactRiverValues(state, start, rules.TotalChips(), grid)
			if err != nil {
				return Episode{}, err
			}
		}
		if exactOpenShove && s.actor == start.Traverser && legal == 3 && start.Boundary.Active() == 2 {
			if delta, ok := state.OpenShoveDelta(); ok {
				// Relative to folding: subtracting a common payoff has no
				// effect on the centered target. Never replace the TD backup.
				s.exact = &Values{0, delta / float64(rules.TotalChips())}
			}
		}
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
			// Cap the sampled correction only in the supervised label shared
			// by R/r. The original state value still backs up to the parent.
			labelMean := mean
			if s.exact != nil {
				q = *s.exact
				labelMean = q[0]*s.sigma[0] + q[1]*s.sigma[1]
				if s.observation.Globals[0] == 0 {
					out.ExactOpenShove++
				} else {
					out.ExactTerminal++
				}
			} else if importanceCap > 0 && s.xi[s.action] < 1/importanceCap {
				q, labelMean, err = correctedValues(s.q, s.sigma, s.xi, mask, s.action, child, importanceCap)
				if err != nil {
					return Episode{}, err
				}
			}
			for a := range q {
				if mask&(1<<a) != 0 {
					q[a] -= labelMean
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

func exactRiverValues(state poker.State, start Start, total int, grid [poker.ActionCount]poker.Action) (*Values, error) {
	var values Values
	for a := range 2 {
		leaf, err := state.NextInHand(grid[a])
		if err != nil {
			return nil, err
		}
		if !leaf.Terminal() {
			return nil, nil
		}
		v, err := handPayoff(leaf, start.Boundary, total)
		if err != nil {
			return nil, err
		}
		values[a] = v[start.Traverser]
	}
	return &values, nil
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
