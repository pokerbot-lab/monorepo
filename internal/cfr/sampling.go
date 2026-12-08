package cfr

import (
	"context"
	"fmt"
	"math"
	"math/bits"
	"math/rand/v2"

	"pokerlab/internal/poker"
)

type Distribution [poker.ActionCount]float64
type Targets [poker.ActionCount]float32

func Uniform(mask uint8) (p Distribution) {
	n := bits.OnesCount8(mask)
	for i := range p {
		if mask&(1<<i) != 0 {
			p[i] = 1 / float64(n)
		}
	}
	return p
}

func FromNetwork(values [poker.ActionCount]float32, mask uint8, logits bool) (p Distribution) {
	hi := math.Inf(-1)
	for i, x := range values {
		if mask&(1<<i) != 0 {
			hi = max(hi, float64(x))
		}
	}
	sum := 0.0
	for i, x := range values {
		if mask&(1<<i) != 0 {
			if logits {
				p[i] = math.Exp(float64(x) - hi)
			} else {
				p[i] = max(0, float64(x))
			}
			sum += p[i]
		}
	}
	if sum == 0 {
		return Uniform(mask)
	}
	for i := range p {
		p[i] /= sum
	}
	return p
}

func (p Distribution) Sample(r *rand.Rand) int {
	return p.sampleUnit(r.Float64())
}

func (p Distribution) sampleUnit(u float64) int {
	last := -1
	for i, x := range p {
		if x > 0 {
			last = i
			u -= x
			if u < 0 {
				return i
			}
		}
	}
	return last
}

func Regrets(values Distribution, strategy Distribution, mask uint8) (float64, Targets) {
	var mean float64
	var out Targets
	for i, v := range values {
		mean += v * strategy[i]
	}
	for i, v := range values {
		if mask&(1<<i) != 0 {
			out[i] = float32(v - mean)
		}
	}
	return mean, out
}

// A node is either a leaf, a chance node (actor -1) or a decision.
// The caller supplies chance probabilities where they aren't already drawn
// by the seeded game, and a continuation value at any truncated leaves.
type Node[S any] struct {
	Leaf        bool
	Value       float64
	Actor       int
	Legal       uint8
	Probability Distribution
	Child       func(int) (S, error)
	resolve     func(context.Context) (float64, error) // A leaf with an independent continuation RNG.
}

func External[S any](ctx context.Context, state S, traverser int, random *rand.Rand,
	describe func(context.Context, S) (Node[S], error), record func(S, Targets) error,
) (float64, error) {
	return walkExternal(ctx, state, traverser, random, describe,
		func(n Node[S]) (float64, error) {
			if n.resolve != nil {
				return n.resolve(ctx)
			}
			return n.Value, nil
		}, func(state S, n Node[S], children [poker.ActionCount]float64) (float64, error) {
			mean, regrets := Regrets(children, n.Probability, n.Legal)
			return mean, record(state, regrets)
		})
}

// All schedulers share one depth-first walk, and only this walk advances
// the RNG that samples opponents within the expanded hand.
func walkExternal[S, V any](ctx context.Context, state S, traverser int, random *rand.Rand,
	describe func(context.Context, S) (Node[S], error), leaf func(Node[S]) (V, error),
	decision func(S, Node[S], [poker.ActionCount]V) (V, error),
) (V, error) {
	var zero V
	if err := ctx.Err(); err != nil {
		return zero, err
	}
	node, err := describe(ctx, state)
	if err != nil {
		return zero, err
	}
	if node.Leaf {
		return leaf(node)
	}
	next := func(i int) (V, error) {
		child, err := node.Child(i)
		if err != nil {
			return zero, err
		}
		return walkExternal(ctx, child, traverser, random, describe, leaf, decision)
	}
	if node.Actor != traverser {
		i := node.Probability.Sample(random)
		if i < 0 || node.Legal&(1<<i) == 0 {
			return zero, fmt.Errorf("empty or invalid node policy")
		}
		return next(i)
	}
	var values [poker.ActionCount]V
	for i := range values {
		if node.Legal&(1<<i) != 0 {
			values[i], err = next(i)
			if err != nil {
				return zero, err
			}
		}
	}
	return decision(state, node, values)
}
