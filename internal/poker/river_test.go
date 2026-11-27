package poker

import (
	"errors"
	"math"
	"reflect"
	"testing"

	"google.golang.org/protobuf/proto"
)

func reachRiver(t *testing.T, s State) State {
	t.Helper()
	for !s.IsHeadsUpRiver() {
		if s.Terminal() || s.Hand != 1 {
			t.Fatal("did not reach river in the initial hand")
		}
		s = next(t, s, Action{Kind: CheckCall})
	}
	return s
}

func TestRiverPrefixIgnoresHiddenHandsAndFutureDeck(t *testing.T) {
	s := reachRiver(t, NewHeadsUp(rules(t), 123, 750, 5))
	view, err := s.RiverPublic()
	if err != nil {
		t.Fatal(err)
	}
	if len(view.Prefix) != 6 {
		t.Fatalf("wanted six public decisions, got %d", len(view.Prefix))
	}
	for i, step := range view.Prefix {
		o := step.WithHand([2]Card{2, 17}).Observation()
		for j, c := range o.Cards[2:] {
			if i < 2 && c != 0 || i < 4 && j >= 3 && c != 0 || i < 6 && j == 4 && c != 0 {
				t.Fatal("range input sees a later public card too early")
			}
		}
	}
	orig, err := view.Tree(512)
	if err != nil {
		t.Fatal(err)
	}
	s.seed ^= 0xcafe
	s.holes = [Seats][2]Card{{0, 42}, {12, 40}, {2, 17}}
	modified, err := s.RiverPublic()
	if err != nil || !reflect.DeepEqual(view, modified) {
		t.Fatal("actual hidden hands or tournament seed changed public computation")
	}
	ob := s.Observation()
	p := modified.root
	p.holes[p.Actor] = s.OwnHole()
	if !proto.Equal(ob, p.Observation()) {
		t.Fatal("constructed root observation differs from simulator")
	}
	leaf := orig[orig[orig[0].Child[1]].Child[1]]
	if leaf.Player != -1 || math.Abs(leaf.Payoffs[0][Win]-100.0/1500) > 1e-12 ||
		leaf.Payoffs[0][Tie] != 0 || math.Abs(leaf.Payoffs[0][Lose]+100.0/1500) > 1e-12 {
		t.Fatalf("wrong check/check showdown payoff: %v", leaf)
	}
}

func TestRiverTreeReturnsUncalledAllInAndRespectsLimits(t *testing.T) {
	s := reachRiver(t, NewHeadsUp(rules(t), 123, 750, 5))
	v, err := s.RiverPublic()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := v.Tree(1); !errors.Is(err, ErrRiverNodeLimit) {
		t.Fatalf("missing tree budget: %v", err)
	}
	nodes, err := v.Tree(512)
	if err != nil {
		t.Fatal(err)
	}
	call := nodes[nodes[0].Child[5]]
	folded, called := nodes[call.Child[0]], nodes[call.Child[1]]
	if folded.Player != -1 || called.Player != -1 {
		t.Fatal("river leaf incorrectly opens another hand")
	}
	if math.Abs(folded.Payoffs[0][Tie]-100.0/1500) > 1e-12 ||
		called.Payoffs[0] != [3]float64{-0.5, 0, 0.5} {
		t.Fatalf("bad river all-in accounting: folded %v called %v", folded.Payoffs[0], called.Payoffs[0])
	}
}

func TestRiverRejectsOffGridPriorRaise(t *testing.T) {
	s := NewHeadsUp(rules(t), 123, 750, 5)
	s = next(t, s, Action{Kind: Raise, To: 201})
	s = reachRiver(t, s)
	if _, err := s.RiverPublic(); !errors.Is(err, ErrRiverOffGrid) {
		t.Fatalf("unexpected off-grid range behavior: %v", err)
	}
}
