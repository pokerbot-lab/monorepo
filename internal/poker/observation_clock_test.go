package poker

import (
	"testing"

	"google.golang.org/protobuf/proto"
)

func TestExpiredBlindClockDistinguishesLegalTournamentContinuations(t *testing.T) {
	r, err := LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	r.ExactBlindClock = true
	check := Action{Kind: CheckCall}
	play := func(s State, actions int, a Action) State {
		for range actions {
			s = next(t, s, a)
		}
		return s
	}
	// Hand one: equal showdown stacks, but betting last after two
	// checks takes two more actions than betting first.
	flop := play(New(r, 25142), 3, check)
	finishFirst := func(n int) State {
		s := play(flop, n, check)
		s = next(t, s, Action{Kind: Raise, To: 20})
		return play(s, 8, check)
	}
	a, b := finishFirst(0), finishFirst(2)
	if a.Hand != 2 || b.Hand != 2 || a.Clock != 53 || b.Clock != 61 || a.Players != b.Players {
		t.Fatalf("did not construct equal stacks with different clocks: %d/%d", a.Clock, b.Clock)
	}
	// Check down hand two, then reach the same decision on the flop
	// of hand three. Both clocks now exceed 120.
	a, b = play(a, 12, check), play(b, 12, check)
	if a.Hand != 3 || b.Hand != 3 || a.HandStart != 106 || b.HandStart != 114 {
		t.Fatalf("wrong hand three boundary: %d/%d", a.HandStart, b.HandStart)
	}
	legacy := a
	legacy.rules.ExactBlindClock = false
	ba, okA := a.Boundary()
	bl, okL := legacy.Boundary()
	if !okA || !okL || !proto.Equal(ba, bl) {
		t.Fatal("changed the fresh-hand Value contract")
	}
	a, b = play(a, 4, check), play(b, 4, check)
	oldA, oldB := a.ObservationWithClock(false), b.ObservationWithClock(false)
	newA, newB := a.Observation(), b.Observation()
	if a.Clock != 122 || b.Clock != 130 || oldA.Globals[4] != 0 || !proto.Equal(oldA, oldB) {
		t.Fatal("obs-v1 did not exhibit the expected alias")
	}
	if !newA.ExactBlindClock || !newB.ExactBlindClock || newA.Globals[4] != 14 || newB.Globals[4] != 6 {
		t.Fatal("obs-v2 did not retain the exact clock")
	}
	newA.Globals[4], newB.Globals[4] = 0, 0
	newA.ExactBlindClock, newB.ExactBlindClock = false, false
	if !proto.Equal(newA, oldA) || !proto.Equal(newB, oldB) {
		t.Fatal("clock mode altered unrelated information")
	}
	// Six minimum raises on each remaining street, keeping enough
	// chips to play the next hand. Identical actions; different blinds.
	finishThird := func(s State) State {
		s = play(s, 1, check) // Second flop check (one already taken).
		for street := 1; street <= 3; street++ {
			if street > 1 {
				s = play(s, 4-street, check) // Two on turn, one on river.
			}
			for n := 1; n <= 6; n++ {
				grid, mask := s.Grid()
				if mask&(1<<2) == 0 || grid[2] != (Action{Kind: Raise, To: 20 * n}) {
					t.Fatalf("the minimum raise is not on the grid: street %d raise %d", street, n)
				}
				s = next(t, s, grid[2])
			}
			s = play(s, 2, check)
		}
		return s
	}
	a, b = finishThird(a), finishThird(b)
	if a.Hand != 4 || b.Hand != 4 || a.HandStart != 239 || b.HandStart != 247 ||
		a.Observation().Globals[7] != 30 || b.Observation().Globals[7] != 40 {
		t.Fatalf("failed to reproduce different successor blinds: %d/%d at %d/%d",
			a.Level, b.Level, a.HandStart, b.HandStart)
	}
}
