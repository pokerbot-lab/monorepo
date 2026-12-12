package poker

import "pokerlab/internal/wire"

const ObservationVersion = "obs-v1:grid-v1"
const ExactClockObservationVersion = "obs-v2:grid-v1"
const BaselineObservationVersion = "vr-q-obs-v1:grid-v1"

func (r Rules) ObservationSchema() string {
	if r.ExactBlindClock {
		return ExactClockObservationVersion
	}
	return ObservationVersion
}

// Cards: hole[2], flop[3], turn, river. Zero denotes an undealt card.
// Globals: street, active, hand, level, seconds left, elapsed hand time,
// nominal blinds, pot, to-call, current bet, last full raise, relative
// button/SB/BB, total chips; then each relative seat's stack, total/street
// contributions and status (0 out, 1 folded, 2 all-in, 3 live); then
// the four abstract raise-to sizes (zero for illegal).
// Each history token: relative actor, kind, street, raise-to/paid-to,
// chips added, pot after action. No hidden state enters this layout.
func (s State) Observation() *wire.Observation {
	return s.ObservationWithClock(s.UsesExactBlindClock())
}

func (s State) UsesExactBlindClock() bool { return s.rules.ExactBlindClock }

// ObservationWithClock lets a frozen obs-v1 opponent play at an obs-v2
// table (and vice versa). Only decision observations change: at a
// fresh-hand Value boundary the old clock was already exact.
func (s State) ObservationWithClock(exact bool) *wire.Observation {
	return s.observationFor(s.Actor, exact)
}

// BaselineView is training-only. Cards and seat indices are from the
// beneficiary's perspective; ToCall and the action grid describe the actor.
// The actor is explicit so a critic never has to guess whose action it values.
type BaselineView struct {
	View          *wire.Observation
	RelativeActor int32
}

func (s State) BaselineObservation(beneficiary int) (BaselineView, bool) {
	if s.Terminal() || beneficiary < 0 || beneficiary >= Seats || s.Players[beneficiary].Finish != 0 {
		return BaselineView{}, false
	}
	return BaselineView{
		View:          s.observationFor(beneficiary, s.UsesExactBlindClock()),
		RelativeActor: relativeSeat(beneficiary, s.Actor),
	}, true
}

func (s State) observationFor(observer int, exact bool) *wire.Observation {
	grid, mask := s.Grid()
	if mask == 0 {
		panic("cannot observe a terminal state")
	}
	g := s.publicGlobals(observer)
	if exact {
		// Together with elapsed hand time this recovers the clock even
		// after crossing scheduled levels during a long hand.
		g[4] = int32(s.rules.levelCountdown(s.Level, s.Hand, s.HandStart))
	}
	for _, a := range grid[2:] {
		g = append(g, int32(a.To))
	}
	h := make([]int32, 0, len(s.history)*6)
	for _, e := range s.history {
		h = append(h, relativeSeat(observer, e.Seat), int32(e.Kind), int32(e.Street), int32(e.To), int32(e.Added), int32(e.Pot))
	}
	n := [4]int{0, 3, 4, 5}[s.Street]
	cards := canonicalCards(s.holes[observer], s.board[:n])
	return &wire.Observation{Cards: cards[:], Globals: g, History: h, Legal: uint32(mask), ExactBlindClock: exact}
}

func relativeSeat(observer, seat int) int32 { return int32((seat - observer + Seats) % Seats) }

func (s State) RelativeSeat(seat int) int32 { return relativeSeat(s.Actor, seat) }

// LiveSeatAfter returns the next live seat clockwise, skipping finished seats.
func (s State) LiveSeatAfter(seat int) int { return s.nextLive((seat + 1) % Seats) }

// NextPublic advances one action and stops at the next decision without
// dealing or settling the pot. River evaluators use it to walk an abstract
// public tree while substituting private hands; the ordinary NextInHand instead
// settles the real holes, which would defeat a particle sweep.
func (s State) NextPublic(a Action) (State, error) {
	next, err := s.apply(a)
	if err != nil {
		return s, err
	}
	next.Actor = next.nextDecision((s.Actor+1)%Seats, next.inHand(), next.canAct())
	return next, nil
}

func (s State) isFreshDecision() bool {
	return !s.Terminal() && s.Street == 0 && len(s.history) == 0 && s.Clock == s.HandStart
}

func (s State) publicGlobals(observer int) []int32 {
	left := s.rules.levelCountdown(s.Level, s.Hand, s.Clock)
	b := s.rules.Levels[s.Level]
	g := []int32{
		int32(s.Street), int32(s.Active()), int32(s.Hand), int32(s.Level), int32(left),
		int32(s.Clock - s.HandStart), int32(b[0]), int32(b[1]), int32(s.Pot()),
		int32(s.ToCall()), int32(s.Bet), int32(s.LastFullRaise), relativeSeat(observer, s.Button),
		relativeSeat(observer, s.SB), relativeSeat(observer, s.BB), int32(s.rules.TotalChips()),
	}
	for j := range Seats {
		p := s.Players[(observer+j)%Seats]
		status := int32(3)
		switch {
		case p.Finish != 0:
			status = 0
		case p.Folded:
			status = 1
		case p.Stack == 0:
			status = 2
		}
		g = append(g, int32(p.Stack), int32(p.Paid), int32(p.StreetPaid), status)
	}
	return g
}

var suitPermutations = func() [][4]uint32 {
	var ps [][4]uint32
	for a := uint32(0); a < 4; a++ {
		for b := uint32(0); b < 4; b++ {
			for c := uint32(0); c < 4; c++ {
				for d := uint32(0); d < 4; d++ {
					if 1<<a|1<<b|1<<c|1<<d == 15 {
						ps = append(ps, [4]uint32{a, b, c, d})
					}
				}
			}
		}
	}
	return ps
}()

func canonicalCards(holes [2]Card, board []Card) (best [7]uint32) {
	best[0] = 53
	for _, perm := range suitPermutations {
		encode := func(c Card) uint32 { return perm[c.Suit()]*13 + uint32(c.Rank()) + 1 }
		x := [7]uint32{encode(holes[0]), encode(holes[1])}
		x[0], x[1] = min(x[0], x[1]), max(x[0], x[1])
		for j, c := range board {
			x[j+2] = encode(c)
		}
		if len(board) >= 3 {
			x[2], x[3] = min(x[2], x[3]), max(x[2], x[3])
			x[3], x[4] = min(x[3], x[4]), max(x[3], x[4])
			x[2], x[3] = min(x[2], x[3]), max(x[2], x[3])
		}
		for i := range x {
			if x[i] < best[i] {
				best = x
				break
			}
			if x[i] > best[i] {
				break
			}
		}
	}
	return best
}
