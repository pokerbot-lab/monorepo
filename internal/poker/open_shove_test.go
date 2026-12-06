package poker

import "testing"

func TestPreflopShareAgainstAllShowdowns(t *testing.T) {
	// Shared rank, same-suit blockers, wheels, flushes and split pots.
	h, v := [2]Card{1, 6}, [2]Card{19, 38}
	one, two := [7]Card{h[0], h[1]}, [7]Card{v[0], v[1]}
	var total, points int
	var visit func(int, Card)
	visit = func(n int, lo Card) {
		if n == 7 {
			x, y := Rank7(one), Rank7(two)
			if x > y {
				points += 2
			} else if x == y {
				points++
			}
			total++
			return
		}
		for c := lo; c < 52; c++ {
			if c == h[0] || c == h[1] || c == v[0] || c == v[1] {
				continue
			}
			one[n], two[n] = c, c
			visit(n+1, c+1)
		}
	}
	visit(2, 0)
	if total != preflopBoards || preflopShare(h, v) != float64(points)/float64(2*total) ||
		preflopShare(v, h) != float64(2*total-points)/float64(2*total) {
		t.Fatal("rank-table shortcut does not reproduce exhaustive settlement")
	}
}

func TestOpenJamEffectivePotAndBlockers(t *testing.T) {
	r, err := LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, chips := range []int{980, 520, 45} {
		s, err := (HandBoundary{Hand: 15, Clock: 230, Button: 0, Stacks: [3]int{chips, 1500 - chips, 0}}).Redeal(r, 1, 77)
		if err != nil {
			t.Fatal(err)
		}
		if _, ok := s.OpenShoveDelta(); ok {
			t.Fatal("unopened pot")
		}
		grid, _ := s.Grid()
		if chips == 980 {
			limp, _ := s.NextInHand(grid[1])
			g, _ := limp.Grid()
			raised, _ := limp.NextInHand(g[5])
			if _, ok := raised.OpenShoveDelta(); ok {
				t.Fatal("limp-shove")
			}
		}
		s, err = s.NextInHand(grid[5])
		if err != nil {
			t.Fatal(err)
		}
		g, mask := s.Grid()
		leaf, err := s.NextInHand(g[1])
		if err != nil || !leaf.Terminal() || mask != 3 {
			t.Fatal("call is not terminal")
		}
		e := preflopShare(s.holes[1], s.holes[0])
		want := e*float64(2*min(chips, 1500-chips)) - float64(min(chips, 1500-chips)-30)
		got, ok := s.OpenShoveDelta()
		if !ok || got != want {
			t.Fatalf("stacks %d: %g != %g", chips, got, want)
		}
		s.board = [5]Card{}
		s.holes[2] = [2]Card{}
		if x, ok := s.OpenShoveDelta(); !ok || x != got {
			t.Fatal("future or eliminated cards leaked into equity")
		}
	}
}
