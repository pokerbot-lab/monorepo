package cfr

import (
	"context"
	"fmt"
	"math/rand/v2"

	poker "github.com/pokerbot-lab/poker-core/game"
	corepolicy "github.com/pokerbot-lab/poker-core/policy"
)

type Distribution = corepolicy.Distribution
type Targets = corepolicy.Targets

func Uniform(mask uint16) Distribution { return corepolicy.Uniform(mask) }
func FromNetwork(values [poker.ActionCount]float32, mask uint16, logits bool) Distribution {
	return corepolicy.FromNetwork(values, mask, logits)
}
func Regrets(values, strategy Distribution, mask uint16) (float64, Targets) {
	return corepolicy.Regrets(values, strategy, mask)
}

// A node is either a leaf, a chance node (actor -1) or a decision.
// The caller supplies chance probabilities where they aren't already drawn
// by the seeded game, and a continuation value at any truncated leaves.
type Node[S any] struct {
	Leaf        bool
	Value       float64
	Actor       int
	Legal       uint16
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
