package poker

import "fmt"

// RiverAuditHoles is a label API for offline evaluation only. The rows are
// ordered by the physical seats. Do not pass these labels to the resolver
// or include them in observations.
func (s State) RiverAuditHoles() ([Seats][2]Card, error) {
	if !s.IsHeadsUpRiver() {
		return [Seats][2]Card{}, fmt.Errorf("audit labels require a HU river")
	}
	return s.holes, nil
}

// HUAfterRiver is settled public tournament state before the blinds, deck
// or betting of the next hand. It does not retain private cards or a seed.
type HUAfterRiver struct {
	rules               Rules
	players             [Seats]Player
	hand, clock, button int
	startStack          int
	winner              int
}

func (h HUAfterRiver) Winner() int { return h.winner }

func (h HUAfterRiver) ChipShare(seat int) float64 {
	return float64(h.players[seat].Stack) / float64(h.rules.TotalChips())
}

func (h HUAfterRiver) Continue(seed uint64) (State, error) {
	if h.winner >= 0 {
		return State{}, fmt.Errorf("cannot continue terminal HU settlement")
	}
	s := State{rules: h.rules, Players: h.players, seed: seed, Hand: h.hand, Clock: h.clock,
		Actor: -1, startStack: h.startStack}
	s.beginHand(h.button)
	s.advance((s.BB + 1) % Seats)
	return s, nil
}

// AuditRiverAction applies real actions during an offline audit. Unlike
// Next, it stops after settlement without drawing any future cards.
func (s State) AuditRiverAction(a Action) (State, *HUAfterRiver, error) {
	if !s.IsHeadsUpRiver() {
		return s, nil, fmt.Errorf("audit step requires a HU river")
	}
	next, err := s.apply(a)
	if err != nil {
		return s, nil, err
	}
	contenders := next.inHand()
	next.Actor = next.nextDecision((s.Actor+1)%Seats, contenders, next.canAct())
	if next.Actor >= 0 {
		return next, nil, nil
	}
	next.settle(contenders)
	return State{}, next.afterRiver(), nil
}

func (next State) afterRiver() *HUAfterRiver {
	b := &HUAfterRiver{rules: next.rules, players: next.Players, hand: next.Hand,
		clock: next.Clock + next.rules.HandOverheadSeconds, startStack: next.StartStack(), winner: -1}
	if next.Active() == 1 {
		b.winner = next.nextLive(0)
	} else {
		b.button = next.nextHandButton()
	}
	return b
}
