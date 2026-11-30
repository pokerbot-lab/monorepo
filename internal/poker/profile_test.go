package poker

import "testing"

func TestStandaloneHeadsUpAndHandCountClock(t *testing.T) {
	r := rules(t)
	r.StartingPlayers = 2
	r.LevelSeconds, r.LevelHands = 0, 2
	r.ExactBlindClock = true
	if err := r.Validate(); err != nil {
		t.Fatal(err)
	}
	s := New(r, 51)
	for hand, want := range []struct{ bb, left int32 }{{20, 2}, {20, 1}, {30, 2}} {
		g := s.Observation().Globals
		if s.Hand != hand+1 || g[1] != 2 || g[4] != want.left || g[7] != want.bb || g[15] != 1000 || s.SB != s.Button {
			t.Fatalf("hand %d: unexpected standalone HU context %v", hand+1, g)
		}
		b, ok := s.HandBoundary()
		if !ok || !b.Valid(r, s.Actor) {
			t.Fatal("invalid HU boundary")
		}
		s = next(t, s, Action{Kind: Fold})
	}
}
