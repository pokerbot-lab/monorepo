package cfr

import (
	"context"
	"fmt"
	"math"
	"math/bits"
	"math/rand/v2"

	poker "github.com/pokerbot-lab/poker-core/game"
)

// PrefixChoice is audit metadata, never part of a player observation.
// Only the first multi-action hero decision in the specified hand can differ;
// earlier decisions, opponent policies and the target draw are unchanged.
type PrefixChoice struct {
	Slot     int     `json:"slot"`
	Legal    uint16  `json:"legal_mask"`
	Base     float64 `json:"policy_probability"`
	Proposal float64 `json:"proposal_probability"`
	Uniform  float64 `json:"uniform_probability"`
}

type RegretPrefixProbe struct {
	Reached   bool          `json:"reached"`
	Active    int           `json:"active_at_target,omitempty"`
	HeroChips int           `json:"hero_chips_at_target,omitempty"`
	BigBlind  int           `json:"big_blind_at_target,omitempty"`
	Choice    *PrefixChoice `json:"choice,omitempty"`
	// Comparable public target boundary, including transition to HU.
	// Hidden cards, deck seeds and older actions aren't hashed here.
	public prefixBoundary
}

type prefixBoundary struct {
	players       [poker.Seats]poker.Player
	button, actor int
	clock         int
}

type RegretPrefixPair struct {
	TargetHand       int               `json:"target_hand"`
	InterventionHand int               `json:"intervention_hand,omitempty"`
	Baseline         RegretPrefixProbe `json:"on_policy"`
	Explored         RegretPrefixProbe `json:"exploratory"`
	ChangedBoundary  bool              `json:"changed_boundary_if_both_reached"`
}

type PrefixIntervention string

const (
	PrefixPreceding PrefixIntervention = "preceding"
	PrefixFirst     PrefixIntervention = "first"
)

// ProbeRegretPrefixes compares the visit distribution, not model quality.
// It stops at exactly the boundary used by production traversal and
// generates no training example or rollout. Epsilon is bounded to keep the
// one-decision reweighting to uniform (u/b) well-defined and at most 10.
func ProbeRegretPrefixes(ctx context.Context, rules poker.Rules, seed uint64, seat int, table Table,
	epsilon float64, timing PrefixIntervention,
) (RegretPrefixPair, error) {
	var out RegretPrefixPair
	if !(epsilon >= .1 && epsilon <= 1) || seat < 0 || seat >= poker.Seats {
		return out, fmt.Errorf("prefix audit requires epsilon in [0.1,1] and a valid traverser")
	}
	if timing != PrefixPreceding && timing != PrefixFirst {
		return out, fmt.Errorf("unknown prefix intervention %q", timing)
	}
	out.TargetHand = wideRegretTarget(poker.RNG(poker.Seed(seed, 22, uint64(seat))))
	if out.TargetHand > 1 {
		out.InterventionHand = out.TargetHand - 1
		if timing == PrefixFirst {
			out.InterventionHand = 1
		}
	}
	start := poker.New(rules, seed)
	compute := func(mix float64) (RegretPrefixProbe, error) {
		trace := &prefixTrace{hand: out.InterventionHand, epsilon: mix}
		s, err := reachRegretHand(ctx, start, seat, out.TargetHand, table,
			poker.RNG(poker.Seed(seed, 20, uint64(seat))), &Counters{}, trace)
		p := RegretPrefixProbe{Reached: regretHandReached(s, seat, out.TargetHand), Choice: trace.choice}
		if p.Reached {
			p.Active = s.Active()
			p.HeroChips = s.Players[seat].Stack + s.Players[seat].Paid
			p.BigBlind = rules.Levels[s.Level][1]
			p.public = prefixBoundary{s.Players, s.Button, s.Actor, s.Clock}
		}
		return p, err
	}
	var err error
	if out.Baseline, err = compute(0); err != nil {
		return out, err
	}
	if out.Explored, err = compute(epsilon); err != nil {
		return out, err
	}
	out.ChangedBoundary = out.Baseline.Reached && out.Explored.Reached && out.Baseline.public != out.Explored.public
	return out, nil
}

type prefixTrace struct {
	hand    int
	epsilon float64
	choice  *PrefixChoice
}

func regretHandReached(s poker.State, seat, target int) bool {
	return !s.Terminal() && s.Hand == target && s.Players[seat].Finish == 0
}

// A nil trace is the production path, with exactly its original RNG calls
// and action code. The diagnostic uses the same step function elsewhere.
func reachRegretHand(ctx context.Context, s poker.State, seat, target int, table Table,
	r *rand.Rand, c *Counters, trace *prefixTrace,
) (poker.State, error) {
	return reachRegretHandObserved(ctx, s, seat, target, table, r, c, trace, nil)
}

func reachRegretHandObserved(ctx context.Context, s poker.State, seat, target int, table Table,
	r *rand.Rand, c *Counters, trace *prefixTrace, observe func(ObservedAction),
) (poker.State, error) {
	for !s.Terminal() && s.Hand < target && s.Players[seat].Finish == 0 {
		if trace != nil && trace.choice == nil && s.Hand == trace.hand && s.Actor == seat {
			if err := ctx.Err(); err != nil {
				return s, err
			}
			grid, mask := s.Grid()
			if bits.OnesCount16(mask) >= 2 {
				base, err := table[seat](ctx, s, nil)
				if err != nil {
					return s, err
				}
				q, u, err := prefixProposal(base, mask, trace.epsilon)
				if err != nil {
					return s, err
				}
				a := q.Sample(r)
				if a < 0 || q[a] <= 0 {
					return s, fmt.Errorf("empty prefix proposal")
				}
				trace.choice = &PrefixChoice{Slot: a, Legal: mask, Base: base[a], Proposal: q[a], Uniform: u[a]}
				s, err = s.Next(grid[a])
				if err != nil {
					return s, err
				}
				c.Nodes.Add(1)
				continue
			}
		}
		var err error
		s, err = actObserved(ctx, s, table, r, c, observe)
		if err != nil {
			return s, err
		}
	}
	return s, nil
}

func prefixProposal(base Distribution, mask uint16, epsilon float64) (q, u Distribution, err error) {
	u = Uniform(mask)
	var total float64
	for a, p := range base {
		if !(p >= 0 && p <= 1) || mask&(1<<a) == 0 && p != 0 {
			return q, u, fmt.Errorf("invalid policy mass in prefix proposal")
		}
		total += p
		q[a] = (1-epsilon)*p + epsilon*u[a]
	}
	if math.Abs(total-1) > 1e-10 {
		return q, u, fmt.Errorf("prefix policy is not normalized")
	}
	return q, u, nil
}
