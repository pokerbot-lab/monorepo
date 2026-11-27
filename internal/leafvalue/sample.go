package leafvalue

import (
	"context"
	"fmt"
	"math/bits"

	"pokerlab/internal/cfr"
	"pokerlab/internal/poker"
)

type Example struct {
	Boundary cfr.Boundary
	Hero     int // relative to the actor at the public boundary
	Wins     [poker.Seats]int
}

func (e Example) Active() int { return bits.OnesCount8(e.Boundary.Live) }

func (e Example) Replays() int {
	return e.Wins[0] + e.Wins[1] + e.Wins[2]
}

func (e Example) Emit(emit func(cfr.Example) error) error {
	for seat, n := range e.Wins {
		row := (cfr.ValueSample{Boundary: e.Boundary, Winner: seat}).Example()
		for range n {
			if err := emit(row); err != nil {
				return err
			}
		}
	}
	return nil
}

type Captured struct {
	boundary            cfr.Boundary
	public              poker.ContinuationStart
	seats, index, actor int
}

func (c Captured) Active() int { return bits.OnesCount8(c.boundary.Live) }

func profileTable(policy cfr.Agent, opponents [2]cfr.Agent, seats, index int) (cfr.Table, error) {
	var table cfr.Table
	if (seats != 2 && seats != 3) || index < 0 || policy == nil || opponents[0] == nil ||
		seats == 3 && opponents[1] == nil {
		return table, fmt.Errorf("invalid boundary sample geometry or agents")
	}
	hero := index % seats
	if seats == 2 {
		table[1-hero] = opponents[0]
	} else {
		table[(hero+1)%3], table[(hero+2)%3] = opponents[index%2], opponents[1-index%2]
	}
	table[hero] = policy
	return table, nil
}

// Capture selects at most one public leaf per root, before any winner
// labels are generated. It can be reused with different continuation
// profiles without changing observations, stacks or starting positions.
func Capture(ctx context.Context, rules poker.Rules, policy cfr.Agent, opponents [2]cfr.Agent, seats, index int,
	threeOnly bool, seed uint64, counts *cfr.Counters,
) (Captured, bool, error) {
	if counts == nil || threeOnly && seats != 3 {
		return Captured{}, false, fmt.Errorf("invalid boundary capture configuration")
	}
	table, err := profileTable(policy, opponents, seats, index)
	if err != nil {
		return Captured{}, false, err
	}
	var start poker.State
	if seats == 2 {
		start = poker.NewHeadsUp(rules, poker.Seed(seed, 1), rules.StartingStack*(2+index%3)/2, min(3, len(rules.Levels)-1))
	} else {
		start = poker.New(rules, poker.Seed(seed, 1))
	}
	hero := index % seats
	leaf, err := cfr.PlayUntil(ctx, start, table, poker.Seed(seed, 2), counts, func(s poker.State) bool {
		return s.Hand != start.Hand
	})
	if err != nil || leaf.Terminal() || leaf.Players[hero].Finish != 0 || threeOnly && leaf.Active() != 3 {
		return Captured{}, false, err
	}
	public, ok := leaf.ContinuationStart()
	if !ok {
		return Captured{}, false, fmt.Errorf("sample did not stop at a fresh hand")
	}
	b, err := cfr.PublicBoundary(leaf)
	if err != nil {
		return Captured{}, false, err
	}
	return Captured{boundary: b, public: public, seats: seats, index: index, actor: leaf.Actor}, true, nil
}

// Label discards the original RNG/deal and samples fresh continuations.
// One frozen lineup is used for every continuation at this boundary.
func (c Captured) Label(ctx context.Context, policy cfr.Agent, opponents [2]cfr.Agent, replays int,
	seed uint64, counts *cfr.Counters,
) (Example, error) {
	if replays < 1 || counts == nil {
		return Example{}, fmt.Errorf("invalid replay count")
	}
	table, err := profileTable(policy, opponents, c.seats, c.index)
	if err != nil {
		return Example{}, err
	}
	out := Example{Boundary: c.boundary, Hero: (c.index%c.seats - c.actor + poker.Seats) % poker.Seats}
	for i := range replays {
		replay := poker.Seed(seed, 3, uint64(i))
		again, err := c.public.Redeal(poker.Seed(replay, 1))
		if err != nil {
			return Example{}, err
		}
		end, err := cfr.Play(ctx, again, table, poker.Seed(replay, 2), counts)
		if err != nil {
			return Example{}, err
		}
		winner := (end.Winner() - c.actor + poker.Seats) % poker.Seats
		if end.Winner() < 0 || c.boundary.Live&(1<<winner) == 0 {
			return Example{}, fmt.Errorf("continuation winner is not live at the boundary")
		}
		out.Wins[winner]++
	}
	return out, nil
}

func Sample(ctx context.Context, rules poker.Rules, policy cfr.Agent, opponents [2]cfr.Agent, seats, index, replays int,
	threeOnly bool, seed uint64, counts *cfr.Counters,
) (Example, bool, error) {
	c, ok, err := Capture(ctx, rules, policy, opponents, seats, index, threeOnly, seed, counts)
	if err != nil || !ok {
		return Example{}, false, err
	}
	out, err := c.Label(ctx, policy, opponents, replays, seed, counts)
	return out, err == nil, err
}
