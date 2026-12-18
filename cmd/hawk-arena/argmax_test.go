package main

import (
	"testing"

	"pokerlab/internal/cfr"
)

func TestGreedyGrid10(t *testing.T) {
	d := cfr.Distribution{1: .2, 6: .3, 9: .5}
	if greedySlot(d) != 9 {
		t.Fatal("missed largest Grid10 slot")
	}
	d[6], d[9] = .4, .4
	if greedySlot(d) != 6 {
		t.Fatal("unstable tie break")
	}
}
