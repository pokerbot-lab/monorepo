package poker

import "fmt"

// HandBoundary holds public information only, before any action of this hand.
// Stacks are before the blinds. There are no cards, history or RNG in a bank.
type HandBoundary struct {
	Hand   int        `json:"hand"`
	Button int        `json:"button"`
	Clock  int        `json:"clock"`
	Stacks [Seats]int `json:"stacks"`
}

func (s State) HandBoundary() (b HandBoundary, ok bool) {
	if !s.isFreshDecision() {
		return b, false
	}
	return s.openingBoundary(), true
}

func (s State) openingBoundary() (b HandBoundary) {
	b.Hand, b.Button, b.Clock = s.Hand, s.Button, s.HandStart
	for i, p := range s.Players {
		b.Stacks[i] = p.Stack + p.Paid
	}
	return b
}

// FirstTournamentHand and FollowingTournamentHand expose every opening,
// including forced hands which settle without a decision. Their returned
// State can be played with NextInHand, then passed to FollowingTournamentHand.
// FirstTournamentHandWithStack is FirstTournamentHand for a non-default stack,
// which the spin pools mix (300 and 500 chips).
func FirstTournamentHandWithStack(r Rules, seed uint64, stack int) (HandBoundary, State) {
	var stacks [Seats]int
	for i := 0; i < r.PlayersAtStart(); i++ {
		stacks[i] = stack
	}
	s := newAtHandStart(r, seed, stacks, 0, 0)
	s.startStack = stack
	b := s.openingBoundary()
	s.advanceHand((s.BB + 1) % Seats)
	return b, s
}

func FirstTournamentHand(r Rules, seed uint64) (HandBoundary, State) {
	s := newAtHandStart(r, seed, startingStacks(r), 0, 0)
	b := s.openingBoundary()
	s.advanceHand((s.BB + 1) % Seats)
	return b, s
}

// A zero boundary with no error means the tournament has a winner.
func (s State) FollowingTournamentHand() (HandBoundary, State, error) {
	if !s.Terminal() || s.Hand < 1 || s.Pot() != 0 {
		return HandBoundary{}, s, fmt.Errorf("next hand requires a settled pot")
	}
	if s.Winner() != -1 {
		return HandBoundary{}, s, nil
	}
	if s.Active() == 0 {
		return HandBoundary{}, s, fmt.Errorf("settled hand has no live player")
	}
	if !s.beginFollowingHand() {
		return HandBoundary{}, s, nil
	}
	b := s.openingBoundary()
	s.advanceHand((s.BB + 1) % Seats)
	return b, s, nil
}

func (b HandBoundary) Active() (n int) {
	for _, stack := range b.Stacks {
		if stack > 0 {
			n++
		}
	}
	return n
}

// Blinds returns the scheduled blinds at this validated public opening.
func (b HandBoundary) Blinds(r Rules) [2]int {
	return r.Levels[r.levelAt(b.Hand, b.Clock)]
}

func (b HandBoundary) Valid(r Rules, seat int) bool {
	if b.Hand < 1 || b.Clock < 0 || b.Button < 0 || b.Button >= Seats || b.Stacks[b.Button] <= 0 ||
		seat < 0 || seat >= Seats || b.Stacks[seat] <= 0 || b.Active() < 2 {
		return false
	}
	total := 0
	for _, stack := range b.Stacks {
		if stack < 0 || stack > r.TotalChips() {
			return false
		}
		total += stack
	}
	return total == r.TotalChips()
}

// Redeal uses the same blind, seat and betting engine as an ordinary start.
// It never crosses into a later hand.
func (b HandBoundary) Redeal(r Rules, seat int, seed uint64) (State, error) {
	if !b.Valid(r, seat) {
		return State{}, fmt.Errorf("invalid hand boundary")
	}
	s := State{seed: seed, rules: r, Hand: b.Hand - 1, Clock: b.Clock, Actor: -1}
	for i, stack := range b.Stacks {
		s.Players[i].Stack = stack
		if stack == 0 {
			s.Players[i].Finish = Seats
		}
	}
	s.beginHand(b.Button)
	s.advanceHand((s.BB + 1) % Seats)
	return s, nil
}
