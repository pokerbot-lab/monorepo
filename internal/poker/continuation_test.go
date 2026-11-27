package poker

import (
	"reflect"
	"testing"

	"google.golang.org/protobuf/proto"
)

func TestContinuationRedealsWithoutChangingPublicBoundary(t *testing.T) {
	r, err := LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range []State{New(r, 33), NewHeadsUp(r, 71, 950, 3)} {
		b, ok := s.ContinuationStart()
		if !ok {
			t.Fatal("fresh public boundary rejected")
		}
		orig, ok := s.Boundary()
		if !ok {
			t.Fatal("invalid boundary fixture")
		}
		hidden := s
		hidden.seed ^= 233
		hidden.holes = [Seats][2]Card{{34, 35}, {51, 50}, {48, 49}}
		hidden.board = [5]Card{44, 45, 46, 47, 48}
		c, ok := hidden.ContinuationStart()
		if !ok || !reflect.DeepEqual(b, c) {
			t.Fatal("boundary carried the original hidden deal")
		}
		a, err := b.Redeal(17)
		d, err2 := c.Redeal(223)
		if err != nil || err2 != nil || a.holes == d.holes {
			t.Fatalf("redeal did not renew hidden cards: %v %v", err, err2)
		}
		x, ax := a.Boundary()
		y, ay := d.Boundary()
		if !ax || !ay || !proto.Equal(orig, x) || !proto.Equal(orig, y) {
			t.Fatal("redeal changed actor, clock, blinds or public stacks")
		}
		next, err := s.Next(Action{Kind: CheckCall})
		if err != nil {
			t.Fatal(err)
		}
		if _, ok := next.ContinuationStart(); ok {
			t.Fatal("mid-hand state was treated as a fresh continuation")
		}
	}
}
