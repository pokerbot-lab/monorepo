package main

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"hash"

	wire "github.com/pokerbot-lab/poker-core/observation"
	"google.golang.org/protobuf/proto"
)

// dedupKey is a coarse, deliberately lossy projection used only by the
// info-state row cap. The network still receives the exact Observation.
//
// Preflop: position, canonical hole cards, effective stack in 2-BB steps and
// the exact action history.
// Postflop: street, position, made-hand category, board texture, SPR in
// half-pot steps and the exact action history.
func dedupKey(observation []byte) ([32]byte, error) {
	var o wire.Observation
	if err := proto.Unmarshal(observation, &o); err != nil {
		return sha256.Sum256(observation), err
	}
	if len(o.Globals) < 32 {
		return sha256.Sum256(observation), fmt.Errorf("observation has %d globals", len(o.Globals))
	}
	h := sha256.New()
	write := func(v uint32) {
		var b [4]byte
		binary.LittleEndian.PutUint32(b[:], v)
		_, _ = h.Write(b[:])
	}
	g := o.Globals
	street := uint32(g[0])
	active := uint32(g[1])
	position := uint32(g[12])
	bb := int(g[7])
	if bb < 1 {
		bb = 1
	}
	effective := effectiveStack(g)
	if street == 0 {
		r1, r2, suited := holeShape(o.Cards)
		write(street)
		write(active)
		write(position)
		write(uint32(r1*13 + r2))
		write(boolWord(suited))
		write(uint32(roundTo(effective, 2*bb)))
		write(o.Legal)
		writeHistory(h, o.History)
		return sum(h), nil
	}
	category, texture, spr := postflopShape(o.Cards, g, effective)
	write(street)
	write(active)
	write(position)
	write(uint32(category))
	write(uint32(texture.suits))
	write(uint32(texture.topRank))
	write(boolWord(texture.paired))
	write(boolWord(texture.straight))
	write(uint32(spr))
	write(o.Legal)
	writeHistory(h, o.History)
	return sum(h), nil
}

func sum(h hash.Hash) (out [32]byte) {
	copy(out[:], h.Sum(nil))
	return out
}

func boolWord(v bool) uint32 {
	if v {
		return 1
	}
	return 0
}

func roundTo(v, step int) int {
	if step < 1 {
		step = 1
	}
	if v < 0 {
		v = 0
	}
	return (v + step/2) / step * step
}

func writeHistory(h hash.Hash, history []int32) {
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], uint32(len(history)))
	_, _ = h.Write(b[:])
	for _, v := range history {
		binary.LittleEndian.PutUint32(b[:], uint32(v))
		_, _ = h.Write(b[:])
	}
}

// effectiveStack uses the smallest non-eliminated stack. This is the stack
// that bounds the current betting tree.
func effectiveStack(g []int32) int {
	best := int(g[15])
	for seat := 0; seat < 3; seat++ {
		status := g[19+4*seat]
		stack := int(g[16+4*seat])
		if status != 0 && stack < best {
			best = stack
		}
	}
	return best
}

func holeShape(cards []uint32) (r1, r2 int, suited bool) {
	if len(cards) < 2 {
		return 0, 0, false
	}
	a, b := int(cards[0]), int(cards[1])
	if a <= 0 || b <= 0 {
		return 0, 0, false
	}
	r1, r2 = (a-1)%13+1, (b-1)%13+1
	if r1 > r2 {
		r1, r2 = r2, r1
	}
	return r1, r2, (a-1)/13 == (b-1)/13
}

type texture struct {
	suits    int
	topRank  int
	paired   bool
	straight bool
}

func postflopShape(cards []uint32, g []int32, effective int) (int, texture, int) {
	var t texture
	board := make([]int, 0, 5)
	suits := [4]int{}
	ranks := [14]int{}
	for i := 2; i < len(cards) && i < 7; i++ {
		c := int(cards[i])
		if c <= 0 {
			continue
		}
		r, s := (c-1)%13+1, (c-1)/13
		board = append(board, r)
		ranks[r]++
		suits[s]++
		t.topRank = max(t.topRank, r)
		if ranks[r] >= 2 {
			t.paired = true
		}
	}
	for _, n := range suits {
		t.suits = max(t.suits, n)
	}
	t.straight = straightPresent(board)
	pot := int(g[8])
	if pot < 1 {
		pot = 1
	}
	spr := roundTo(effective*2/pot, 1) // 0.5-pot units, stored in half units
	return handCategory(cards), t, spr
}

func handCategory(cards []uint32) int {
	ranks := make([]int, 0, 7)
	suits := [4]int{}
	counts := [14]int{}
	for _, c := range cards {
		if c == 0 {
			continue
		}
		r, s := int((c-1)%13+1), int((c-1)/13)
		ranks = append(ranks, r)
		counts[r]++
		suits[s]++
	}
	flushSuit, flushCount := 0, 0
	for s, n := range suits {
		if n > flushCount {
			flushSuit, flushCount = s, n
		}
	}
	flush := flushCount >= 5
	if flush {
		flushRanks := make([]int, 0, 5)
		for _, c := range cards {
			if c != 0 && int((c-1)/13) == flushSuit {
				flushRanks = append(flushRanks, int((c-1)%13+1))
			}
		}
		if straightPresent(flushRanks) {
			return 8
		}
	}
	if straightPresent(ranks) {
		return 4
	}
	if flush {
		return 5
	}
	four, three, pairs := 0, 0, 0
	for _, n := range counts {
		switch {
		case n == 4:
			four++
		case n == 3:
			three++
		case n == 2:
			pairs++
		}
	}
	switch {
	case four > 0:
		return 7
	case three > 0 && (pairs > 0 || three > 1):
		return 6
	case three > 0:
		return 3
	case pairs > 1:
		return 2
	case pairs == 1:
		return 1
	default:
		return 0
	}
}

func straightPresent(ranks []int) bool {
	var mask uint16
	for _, r := range ranks {
		if r >= 1 && r <= 13 {
			mask |= 1 << uint(r)
		}
	}
	// Wheel: A-2-3-4-5.
	if mask&(1<<1|1<<2|1<<3|1<<4|1<<5) == 1<<1|1<<2|1<<3|1<<4|1<<5 {
		return true
	}
	for high := 6; high <= 13; high++ {
		need := uint16(0)
		for r := high - 4; r <= high; r++ {
			need |= 1 << uint(r)
		}
		if mask&need == need {
			return true
		}
	}
	return false
}
