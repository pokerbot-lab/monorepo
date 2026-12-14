package main

import (
	"testing"

	wire "github.com/pokerbot-lab/poker-core/observation"
	"google.golang.org/protobuf/proto"
)

func observationBytes(t *testing.T, cards []uint32, stack int, history []int32) []byte {
	t.Helper()
	g := make([]int32, 32)
	g[0] = 0  // street
	g[1] = 3  // active
	g[2] = 1  // hand
	g[7] = 20 // BB
	g[8] = 30 // pot
	g[15] = 1500
	for seat := 0; seat < 3; seat++ {
		g[16+4*seat] = int32(stack)
		g[19+4*seat] = 3
	}
	raw, err := proto.Marshal(&wire.Observation{Cards: cards, Globals: g, History: history, Legal: 0b111111})
	if err != nil {
		t.Fatal(err)
	}
	return raw
}

func TestDedupKeyRoundsPreflopStacks(t *testing.T) {
	a := observationBytes(t, []uint32{1, 14}, 500, nil)
	b := observationBytes(t, []uint32{1, 14}, 502, nil)
	ka, err := dedupKey(a)
	if err != nil {
		t.Fatal(err)
	}
	kb, err := dedupKey(b)
	if err != nil {
		t.Fatal(err)
	}
	if ka != kb {
		t.Fatal("1-2 chip stack difference must share a preflop cap key")
	}
	c := observationBytes(t, []uint32{1, 14}, 540, nil)
	kc, err := dedupKey(c)
	if err != nil {
		t.Fatal(err)
	}
	if ka == kc {
		t.Fatal("different 2-BB stack bucket must not share a key")
	}
}

func TestDedupKeyCardAndHistorySensitivity(t *testing.T) {
	a := observationBytes(t, []uint32{1, 14}, 500, nil)
	b := observationBytes(t, []uint32{2, 14}, 500, nil)
	ka, _ := dedupKey(a)
	kb, _ := dedupKey(b)
	if ka == kb {
		t.Fatal("different hole cards must differ")
	}
	c := observationBytes(t, []uint32{1, 14}, 500, []int32{0, 2, 0, 20, 20, 20})
	kc, _ := dedupKey(c)
	if ka == kc {
		t.Fatal("different action history must differ")
	}
}

func TestHandCategory(t *testing.T) {
	// Five consecutive ranks in one suit: straight flush.
	if got := handCategory([]uint32{9, 10, 11, 12, 13}); got != 8 {
		t.Fatalf("straight flush category = %d", got)
	}
	// Flush without straight: 2,4,6,8,10 of one suit.
	if got := handCategory([]uint32{2, 4, 6, 8, 10}); got != 5 {
		t.Fatalf("flush category = %d", got)
	}
	// Full house.
	if got := handCategory([]uint32{1, 14, 27, 2, 15}); got != 6 {
		t.Fatalf("full house category = %d", got)
	}
}
