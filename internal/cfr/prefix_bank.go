package cfr

import (
	"context"
	"fmt"

	poker "github.com/pokerbot-lab/poker-core/game"
)

// CollectHandBoundaries admits a candidate at the first decision of each
// reached hand, before seeing any action or outcome from that hand. Frozen
// agents play the unmodified trajectory, including after a candidate is saved.
func CollectHandBoundaries(ctx context.Context, rules poker.Rules, seed uint64, seat, horizon int, table Table,
	c *Counters, actions *TraversalActions,
) ([]poker.HandBoundary, error) {
	return collectHandBoundaries(ctx, rules, seed, seat, horizon, table, c, actions, false)
}

// CollectThreeMaxBoundaries plays a fresh natural tournament and stops when
// three-handed play is no longer reachable. There is no change to its policies,
// deals, clocks or stacks before that point.
func CollectThreeMaxBoundaries(ctx context.Context, rules poker.Rules, seed uint64, seat, horizon int, table Table,
	c *Counters,
) ([]poker.HandBoundary, error) {
	return collectHandBoundaries(ctx, rules, seed, seat, horizon, table, c, nil, true)
}

func collectHandBoundaries(ctx context.Context, rules poker.Rules, seed uint64, seat, horizon int, table Table,
	c *Counters, actions *TraversalActions, threeMaxOnly bool,
) ([]poker.HandBoundary, error) {
	s := poker.New(rules, seed)
	r := poker.RNG(poker.Seed(seed, 20, uint64(seat)))
	out := make([]poker.HandBoundary, 0, min(horizon, 12))
	var observe func(ObservedAction)
	if actions != nil {
		observe = func(a ObservedAction) {
			h := &actions.PrefixOpponents
			if a.Seat == seat {
				h = &actions.PrefixHero
			}
			h.Add(a.Players, a.Street, a.ToCall, a.Slot)
		}
	}
	for !s.Terminal() && s.Hand <= horizon && s.Players[seat].Finish == 0 && (!threeMaxOnly || s.Active() == 3) {
		if b, ok := s.HandBoundary(); ok {
			out = append(out, b)
		}
		if s.Hand == horizon {
			break
		}
		var err error
		s, err = actObserved(ctx, s, table, r, c, observe)
		if err != nil {
			return nil, err
		}
	}
	return out, ctx.Err()
}

// BankedHandRegretRoot runs only the assigned hand, on an independent deal.
// Neither the boundary nor its source seed becomes a model input.
// A nil fork walks serially; its caller must stage the entire root and discard
// all staged rows if the path exceeds the depth guard.
func BankedHandRegretRoot(ctx context.Context, rules poker.Rules, b poker.HandBoundary, seed uint64, seat, iteration int,
	table Table, fork AtomicBranches, c *Counters, actions *ActionHistogram, emit func(Example) error,
) (RootEstimate, error) {
	s, treeSeed, err := bankedHandState(rules, b, seed, seat)
	if err != nil {
		return RootEstimate{TargetHand: b.Hand}, err
	}
	return walkSettledHand(ctx, s, treeSeed, seat, iteration, table, b.Hand, rules.TotalChips(), fork, c, actions, 0, 0, emit)
}

func bankedHandState(rules poker.Rules, b poker.HandBoundary, seed uint64, seat int) (poker.State, uint64, error) {
	treeSeed := poker.Seed(seed, 1937, uint64(b.Hand))
	s, err := b.Redeal(rules, seat, poker.Seed(treeSeed, 1938))
	return s, treeSeed, err
}

// BankedHandHasDecision checks only the opponents' sampled actions before
// the first hero decision, on the exact same fresh deal and RNG as the tree.
// A no-decision hand would produce no learning rows; it needn't take a slot.
func BankedHandHasDecision(ctx context.Context, rules poker.Rules, b poker.HandBoundary, seed uint64, seat int, table Table) (bool, error) {
	s, treeSeed, err := bankedHandState(rules, b, seed, seat)
	key := poker.Seed(treeSeed, 957, uint64(seat))
	for depth := 0; err == nil && !s.Terminal() && s.Players[seat].Finish == 0; depth++ {
		if err := ctx.Err(); err != nil {
			return false, err
		}
		if depth >= DefaultFullRegretMaxActions {
			return false, ErrFullRegretDepth
		}
		if s.Actor == seat {
			return true, nil
		}
		grid, legal := s.Grid()
		p, err := table[s.Actor](ctx, s, nil)
		if err != nil {
			return false, err
		}
		a := treeOpponentSlot(p, key)
		if a < 0 || legal&(1<<a) == 0 {
			return false, fmt.Errorf("empty or invalid opponent policy")
		}
		key = poker.Seed(key, 1, uint64(a))
		s, err = s.NextInHand(grid[a])
		if err != nil {
			return false, err
		}
	}
	return false, err
}
