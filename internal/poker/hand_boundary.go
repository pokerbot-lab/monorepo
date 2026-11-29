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
	b.Hand, b.Button, b.Clock = s.Hand, s.Button, s.HandStart
	for i, p := range s.Players {
		b.Stacks[i] = p.Stack + p.Paid
	}
	return b, true
}

func (b HandBoundary) Active() (n int) {
	for _, stack := range b.Stacks {
		if stack > 0 {
			n++
		}
	}
	return n
}

func (b HandBoundary) Valid(r Rules, seat int) bool {
	if b.Hand < 1 || b.Clock < 0 || b.Button < 0 || b.Button >= Seats || b.Stacks[b.Button] <= 0 ||
		seat < 0 || seat >= Seats || b.Stacks[seat] <= 0 || b.Active() < 2 {
		return false
	}
	total := 0
	for _, stack := range b.Stacks {
		if stack < 0 || stack > Seats*r.StartingStack {
			return false
		}
		total += stack
	}
	return total == Seats*r.StartingStack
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
