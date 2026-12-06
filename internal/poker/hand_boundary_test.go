package poker

import (
	"testing"

	"google.golang.org/protobuf/proto"
)

func TestNaturalHandBoundaryRedealsWithIdenticalPublicState(t *testing.T) {
	r, err := LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	r.ExactBlindClock = true
	var formats [Seats + 1]bool
	var late, newDeal bool
	for seed := uint64(1); seed <= 16; seed++ {
		s := New(r, seed)
		for !s.Terminal() && s.Hand <= 20 {
			if b, ok := s.HandBoundary(); ok {
				n, err := b.Redeal(r, s.Actor, Seed(seed, 1, uint64(b.Hand)))
				if err != nil || n.Terminal() {
					t.Fatalf("redeal: %v", err)
				}
				if other, ok := n.HandBoundary(); !ok || other != b {
					t.Fatalf("redeal changed the bank state: %v / %v", b, other)
				}
				a, c := s.Observation(), n.Observation()
				newDeal = newDeal || s.holes != n.holes && s.board != n.board
				a.Cards, c.Cards = nil, nil
				if s.Actor != n.Actor || !proto.Equal(a, c) {
					t.Fatalf("redeal changed clock, blinds, stacks or legal actions: %v", b)
				}
				late = late || b.Hand >= 15
				formats[b.Active()] = true
			}
			s, err = s.Next(Action{Kind: CheckCall})
			if err != nil {
				t.Fatal(err)
			}
		}
	}
	if !newDeal || !late || !formats[2] || !formats[3] {
		t.Fatalf("did not exercise HU, 3-Max and a changed deck at late starts: %v", formats)
	}
}
