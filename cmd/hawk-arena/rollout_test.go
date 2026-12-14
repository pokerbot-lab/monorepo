package main

import (
	"testing"

	"github.com/pokerbot-lab/poker-core/game"
	"github.com/pokerbot-lab/poker-core/policy"
)

type chipBoundary struct{}

func (chipBoundary) AfterSettlement(s game.State, stacks [3]int, seat int) float64 {
	return float64(stacks[seat]) / float64(s.ChipsInPlay())
}

func TestArenaRolloutIgnoresSimulatorDeal(t *testing.T) {
	rules, err := game.LoadRules("../../config/spin3x4-live.json")
	if err != nil {
		t.Fatal(err)
	}
	r := rolloutPolicy(policy.Random, nil, chipBoundary{})
	for _, s := range []game.State{game.New(rules, 71), game.NewHeadsUp(rules, 91, 500, 0)} {
		s, err = s.NextInHand(game.Action{Kind: game.CheckCall})
		if err != nil {
			t.Fatal(err)
		}
		v, err := s.SearchPublic()
		if err != nil {
			t.Fatal(err)
		}
		var rivals [3][2]game.Card
		var c game.Card
		for i := range rivals {
			for j := range rivals[i] {
				for c == s.OwnHole()[0] || c == s.OwnHole()[1] {
					c++
				}
				rivals[i][j] = c
				c++
			}
		}
		other, err := v.World(rivals, 200)
		if err != nil {
			t.Fatal(err)
		}
		act := r.agent(77)
		p, err := act(t.Context(), s, nil)
		if err != nil {
			t.Fatal(err)
		}
		q, err := act(t.Context(), other, nil)
		_, legal := s.Grid()
		if err != nil || p != q || !p.Valid(legal) {
			t.Fatal(p, q, err)
		}
	}
	if r.stats()["completed"] != 4 {
		t.Fatal(r.stats())
	}
}
