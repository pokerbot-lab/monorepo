package poker

import "fmt"

// ContinuationStart is a public fresh-hand boundary. It carries no deal,
// seed or betting history. Redealing preserves the tournament state.
type ContinuationStart struct {
	rules               Rules
	players             [Seats]Player
	hand, clock, button int
	actor               int
}

func (s State) ContinuationStart() (ContinuationStart, bool) {
	if !s.isFreshDecision() {
		return ContinuationStart{}, false
	}
	start := ContinuationStart{rules: s.rules, hand: s.Hand, clock: s.Clock, button: s.Button, actor: s.Actor}
	for i, p := range s.Players {
		start.players[i] = Player{Stack: p.Stack + p.Paid, Finish: p.Finish}
	}
	return start, true
}

func (c ContinuationStart) Redeal(seed uint64) (State, error) {
	if c.hand < 1 {
		return State{}, fmt.Errorf("missing continuation boundary")
	}
	s := State{rules: c.rules, Players: c.players, seed: seed, Hand: c.hand - 1, Clock: c.clock, Actor: -1}
	s.beginHand(c.button)
	s.advance((s.BB + 1) % Seats)
	if s.Terminal() || s.Hand != c.hand || s.Actor != c.actor || s.Clock != c.clock {
		return State{}, fmt.Errorf("redeal changed the public continuation")
	}
	return s, nil
}
