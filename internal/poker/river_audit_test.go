package poker

import (
	"reflect"
	"testing"
)

func TestAuditSettlementMatchesEngineAndUsesNewDeck(t *testing.T) {
	s := reachRiver(t, NewHeadsUp(rules(t), 123, 750, 5))
	s = next(t, s, Action{Kind: CheckCall})
	move := Action{Kind: CheckCall}
	want := next(t, s, move)
	_, after, err := s.AuditRiverAction(move)
	if err != nil || after == nil || after.Winner() != -1 {
		t.Fatalf("expected nonterminal settlement: %v %v", after, err)
	}
	if after.ChipShare(0)+after.ChipShare(1) != 1 {
		t.Fatal("settlement loses tournament chips")
	}
	got, err := after.Continue(s.seed)
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Fatal("audit continuation and normal engine disagree with the same next deck")
	}
	fresh, err := after.Continue(98765)
	if err != nil {
		t.Fatal(err)
	}
	if fresh.Players != got.Players || fresh.Button != got.Button || fresh.Clock != got.Clock ||
		fresh.Hand != got.Hand || fresh.Level != got.Level || fresh.seed != 98765 ||
		fresh.holes == got.holes || fresh.board == got.board {
		t.Fatal("fresh rollout changed the public start or reused the previous deck")
	}
}

func TestAuditDoesNotContinueTournamentAfterRiverBust(t *testing.T) {
	for seed := uint64(1); seed < 24; seed++ {
		r := reachRiver(t, NewHeadsUp(rules(t), seed, 750, 5))
		grid, mask := r.Grid()
		if mask&(1<<5) == 0 {
			t.Fatal("fixture has no legal all-in")
		}
		s, settlement, err := r.AuditRiverAction(grid[5])
		if err != nil || settlement != nil {
			t.Fatal("river shove must leave a decision")
		}
		_, after, err := s.AuditRiverAction(Action{Kind: CheckCall})
		if err != nil || after == nil {
			t.Fatalf("missing all-in settlement %v, %v", after, err)
		}
		if w := after.Winner(); w >= 0 {
			if w != next(t, s, Action{Kind: CheckCall}).Winner() || after.ChipShare(w) != 1 {
				t.Fatal("wrong terminal outcome")
			}
			if _, err = after.Continue(23); err == nil {
				t.Fatal("terminal settlement drew another deck")
			}
			return
		}
	}
	t.Fatal("no terminal outcome in seeded all-ins")
}

func TestPublicClosingBranchesMatchRealSettlementsWithoutHiddenDeal(t *testing.T) {
	for seed := uint64(1); seed < 24; seed++ {
		s := reachRiver(t, NewHeadsUp(rules(t), seed, 600, 5))
		grid, mask := s.Grid()
		if mask&(1<<5) == 0 {
			t.Fatal("fixture has no raise")
		}
		s = next(t, s, grid[5])
		v, err := s.RiverPublic()
		if err != nil {
			t.Fatal(err)
		}
		b, ok, err := v.ClosingBranches()
		if err != nil || !ok || b.Seat != s.Actor {
			t.Fatalf("expected closing branches: %+v %v %v", b, ok, err)
		}
		rank := func(seat int) uint32 {
			x := [7]Card{s.holes[seat][0], s.holes[seat][1]}
			copy(x[2:], s.board[:])
			return Rank7(x)
		}
		hero, villain := s.Actor, v.seats[1]
		outcome := Tie
		if rank(hero) > rank(villain) {
			outcome = Win
		} else if rank(hero) < rank(villain) {
			outcome = Lose
		}
		for i, expected := range [2]HUAfterRiver{b.Fold, b.Call[outcome]} {
			grid, _ := s.Grid()
			_, actual, err := s.AuditRiverAction(grid[i])
			if err != nil || !reflect.DeepEqual(&expected, actual) {
				t.Fatalf("seed %d slot %d: public settlement and real engine differ: %v", seed, i, err)
			}
		}
		s.seed++
		s.holes[villain] = [2]Card{0, 0} // deliberately impossible hidden labels
		v, err = s.RiverPublic()
		if err != nil {
			t.Fatal(err)
		}
		got, ok, err := v.ClosingBranches()
		if err != nil || !ok || !reflect.DeepEqual(got, b) {
			t.Fatal("private deal or original seed affected public settlement")
		}
	}
}
