package cfr

import (
	"context"
	"fmt"

	poker "github.com/pokerbot-lab/poker-core/game"
)

type LateRegretMode int32

const (
	OrdinaryRegret LateRegretMode = 0
	LateThreeMax   LateRegretMode = 3
	LateHeadsUp    LateRegretMode = 2
)

// LateRegretStratum preassigns a quarter of the *same* root budget. The
// other six roots of each eight keep their original seeds and trajectories.
func LateRegretStratum(index int) LateRegretMode {
	switch index % 8 {
	case 2:
		return LateThreeMax
	case 6:
		return LateHeadsUp
	default:
		return OrdinaryRegret
	}
}

func (m LateRegretMode) Band() int {
	switch m {
	case LateThreeMax:
		return 0
	case LateHeadsUp:
		return 1
	default:
		return -1
	}
}

// LateRegretStart is shared by the collector and held-out probes. It
// returns only a legally reached boundary and never replaces a missed root.
func LateRegretStart(ctx context.Context, rules poker.Rules, seed uint64, seat int, mode LateRegretMode,
	c *Counters,
) (s poker.State, target int, reached bool, err error) {
	if mode.Band() < 0 || seat < 0 || seat >= poker.Seats {
		return s, 0, false, fmt.Errorf("invalid late regret stratum or seat")
	}
	target = 10 + poker.RNG(poker.Seed(seed, 24, uint64(seat))).IntN(8)
	s, err = reachLateRegretHand(ctx, poker.New(rules, seed), seat, target, mode, c)
	return s, target, err == nil && regretHandReached(s, seat, target) && s.Active() == int(mode), err
}

// Coverage prefixes play legal tournaments, not synthetic edited stacks.
// Passive 3-max samples keep three seats in contention longer. For HU
// samples the other two seats jam/call while the traverser stays out of
// their way; once HU begins both seats play passively until the target.
// These are a separate proposal, not importance-corrected natural reach.
// The prefix never looks at hole cards, future actions or the winner.
func reachLateRegretHand(ctx context.Context, s poker.State, seat, target int, mode LateRegretMode, c *Counters) (poker.State, error) {
	for !s.Terminal() && s.Hand < target && s.Players[seat].Finish == 0 {
		if err := ctx.Err(); err != nil {
			return s, err
		}
		if mode == LateThreeMax && s.Active() != 3 {
			break // Eliminated seats cannot come back; do not retry this root.
		}
		actions, legal := s.Grid()
		slot := 1
		if mode == LateHeadsUp && s.Active() == 3 {
			if s.Actor == seat && legal&1 != 0 {
				slot = 0
			} else if s.Actor != seat && legal&(1<<5) != 0 {
				slot = 5
			}
		}
		next, err := s.Next(actions[slot])
		if err != nil {
			return s, err
		}
		c.Nodes.Add(1)
		s = next
	}
	return s, nil
}
