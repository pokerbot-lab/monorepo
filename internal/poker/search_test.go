package poker

import (
	"errors"
	"reflect"
	"testing"

	"google.golang.org/protobuf/proto"
)

func TestSearchViewDoesNotReadHiddenDeal(t *testing.T) {
	r, err := LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, root := range []State{New(r, 319), NewHeadsUp(r, 885, 750, 0)} {
		for root.Street < 2 && root.Hand == 1 && !root.Terminal() {
			root, err = root.Next(Action{Kind: CheckCall})
			if err != nil {
				t.Fatal(err)
			}
		}
		if root.Street != 2 || root.Hand != 1 {
			t.Fatal("fixture does not reach the turn")
		}
		other := root
		for s := range Seats {
			if s != root.Actor {
				other.holes[s] = [2]Card{49, 51}
			}
		}
		other.seed ^= 112233
		other.board[4] ^= 31 // Could even collide: not part of the public input.
		a, err := root.SearchPublic()
		if err != nil {
			t.Fatal(err)
		}
		b, err := other.SearchPublic()
		if err != nil || !reflect.DeepEqual(a, b) || !proto.Equal(a.Decision().Observation(), root.Observation()) {
			t.Fatal("changing private cards or future deck changed the search view or root observation")
		}
		if a.root.seed != 0 || a.root.holes != [Seats][2]Card{} || a.root.board[4] != 0 {
			t.Fatal("unexpected secret in public search root")
		}
		for _, step := range a.steps {
			for _, c := range step.state.board[[4]int{0, 3, 4, 5}[step.state.Street]:] {
				if c != 0 {
					t.Fatal("public prefix included future cards")
				}
			}
		}
		rivals := root.holes
		w, err := a.World(rivals, 103)
		x, err2 := b.World(rivals, 103)
		if err != nil || err2 != nil || !reflect.DeepEqual(w, x) || w.seed != Seed(103, 1) ||
			!proto.Equal(w.Observation(), root.Observation()) {
			t.Fatalf("failed to reconstruct independent future: %v %v", err, err2)
		}
		wrong := a.hero
		rivals[(root.Actor+1)%Seats], rivals[(root.Actor+2)%Seats] = wrong, wrong
		if _, err := a.World(rivals, 103); err == nil {
			t.Fatal("allowed rival hand to share a blocker with the hero")
		}
	}
}

func TestSearchViewTracksFoldedSeatAndRejectsOffGrid(t *testing.T) {
	r, err := LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	s := New(r, 81)
	folded := s.Actor
	f, err := s.Next(Action{Kind: Fold})
	if err != nil {
		t.Fatal(err)
	}
	view, err := f.SearchPublic()
	if err != nil || view.LiveSeats() != 0b111 || len(view.Prefix()) != 1 || view.Prefix()[0].Seat != folded {
		t.Fatalf("a folded seat must remain part of the joint posterior: %v", err)
	}
	grid, mask := s.Grid()
	for to := 1; to <= s.Players[s.Actor].Stack+s.Players[s.Actor].StreetPaid; to++ {
		a := Action{Kind: Raise, To: to}
		onGrid := false
		for i, g := range grid {
			onGrid = onGrid || mask&(1<<i) != 0 && g == a
		}
		if onGrid || !s.IsLegal(a) {
			continue
		}
		u, err := s.Next(a)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := u.SearchPublic(); !errors.Is(err, ErrSearchOffGrid) {
			t.Fatalf("expected an off-grid fallback, got %v", err)
		}
		return
	}
	t.Fatal("fixture had no off-grid legal raise")
}

func TestSearchPublicReconstructsVariedTournamentPrefixes(t *testing.T) {
	r, err := LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	var seen [Seats + 1][4]int
	for seed := uint64(64); seed < 96; seed++ {
		for _, s := range []State{New(r, seed), NewHeadsUp(r, seed, 750, 1)} {
			rng := RNG(Seed(seed, 62))
			for decisions := 0; !s.Terminal() && decisions < 200; decisions++ {
				view, err := s.SearchPublic()
				if err != nil || !proto.Equal(view.Decision().Observation(), s.Observation()) {
					t.Fatalf("regression at seed=%d hand=%d street=%d: %v", seed, s.Hand, s.Street, err)
				}
				seen[s.Active()][s.Street]++
				grid, mask := s.Grid()
				slot := 1
				if rng.IntN(3) == 0 {
					slot = rng.IntN(ActionCount)
					for mask&(1<<slot) == 0 {
						slot = rng.IntN(ActionCount)
					}
				}
				s, err = s.Next(grid[slot])
				if err != nil {
					t.Fatal(err)
				}
			}
		}
	}
	for _, seats := range []int{2, 3} {
		for street, n := range seen[seats] {
			if n == 0 {
				t.Fatalf("missing randomized prefix fixture for %d players, street %d", seats, street)
			}
		}
	}
}
