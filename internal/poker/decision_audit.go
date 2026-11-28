package poker

import "fmt"

// NewDecisionAuditHand starts a scripted offline fixture through the normal
// blind and betting engine. The fixed deal is never part of an observation.
func NewDecisionAuditHand(r Rules, stacks [Seats]int, hand, button, clock int,
	holes [Seats][2]Card, board [5]Card,
) (State, error) {
	if err := r.Validate(); err != nil {
		return State{}, err
	}
	if hand < 1 || clock < 0 || button < 0 || button >= Seats || stacks[button] <= 0 {
		return State{}, fmt.Errorf("invalid audit hand, clock or button")
	}
	s := State{rules: r, Hand: hand - 1, Clock: clock, Actor: -1}
	var total, live int
	var used uint64
	add := func(c Card) error {
		if c >= 52 || used&(1<<c) != 0 {
			return fmt.Errorf("invalid or repeated audit card %d", c)
		}
		used |= 1 << c
		return nil
	}
	for _, c := range board {
		if err := add(c); err != nil {
			return State{}, err
		}
	}
	for i, n := range stacks {
		if n < 0 {
			return State{}, fmt.Errorf("negative audit stack")
		}
		total += n
		s.Players[i].Stack = n
		if n == 0 {
			s.Players[i].Finish = Seats
			continue
		}
		live++
		for _, c := range holes[i] {
			if err := add(c); err != nil {
				return State{}, err
			}
		}
	}
	if live < 2 || total != Seats*r.StartingStack {
		return State{}, fmt.Errorf("audit stacks are not a live tournament")
	}
	s.beginHand(button)
	s.holes, s.board = holes, board
	if s.advanceHand((s.BB + 1) % Seats) {
		return State{}, fmt.Errorf("audit hand has no first decision")
	}
	return s, nil
}
