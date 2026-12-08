package poker

import "testing"

func TestFillRunoutBoardPreservesVisibleCards(t *testing.T) {
	r := Rules{StartingStack: 750, StartingPlayers: 2, HandOverheadSeconds: 5, ActionSeconds: 4,
		Levels: [][2]int{{10, 20}}, LevelSeconds: 120}
	s := NewHeadsUp(r, 41, 750, 0)
	s.Street = 1
	known := s.board[:3]
	holes := s.holes
	seen := map[Card]bool{}
	for _, c := range known {
		seen[c] = true
	}
	for _, h := range holes {
		seen[h[0]], seen[h[1]] = true, true
	}
	s.fillRunoutBoard(99, 0, 0b11)
	for i, c := range s.board[:3] {
		if c != known[i] {
			t.Fatalf("visible board card %d changed: %v -> %v", i, known[i], c)
		}
	}
	for i := 3; i < 5; i++ {
		if seen[s.board[i]] {
			t.Fatalf("runout card %v duplicates a known card", s.board[i])
		}
		seen[s.board[i]] = true
	}
}
