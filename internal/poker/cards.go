package poker

import "math/rand/v2"

// Card is rank-major within each suit: 0..12 are deuce through ace.
type Card uint8

func (c Card) Rank() int { return int(c) % 13 }
func (c Card) Suit() int { return int(c) / 13 }

// Seed splits reproducible streams without making their results depend on
// goroutine scheduling or on which requests find a cached prediction.
func Seed(seed uint64, parts ...uint64) uint64 {
	for _, p := range parts {
		seed += p + 0x9e3779b97f4a7c15
		seed = (seed ^ (seed >> 30)) * 0xbf58476d1ce4e5b9
		seed = (seed ^ (seed >> 27)) * 0x94d049bb133111eb
		seed ^= seed >> 31
	}
	return seed
}

func RNG(seed uint64) *rand.Rand {
	return rand.New(rand.NewPCG(seed, Seed(seed, 0)))
}

func deck(seed uint64, hand int) [52]Card {
	var d [52]Card
	for i := range d {
		d[i] = Card(i)
	}
	r := RNG(Seed(seed, 1, uint64(hand)))
	r.Shuffle(len(d), func(i, j int) { d[i], d[j] = d[j], d[i] })
	return d
}

// Rank7 returns a score ordered by Hold'em hand strength, evaluating the best
// five of seven cards. A tie has an identical score regardless of suit.
func Rank7(cards [7]Card) uint32 {
	var count [13]int
	var suits [4]uint16
	var ranks uint16
	for _, c := range cards {
		b := uint16(1) << c.Rank()
		ranks |= b
		suits[c.Suit()] |= b
		count[c.Rank()]++
	}
	var flush uint16
	for _, s := range suits {
		if nRanks(s) >= 5 {
			if high := straight(s); high >= 0 {
				return handScore(8, high)
			}
			flush = s
		}
	}
	var four, three, secondPair = -1, -1, -1
	var pairs []int
	for r := 12; r >= 0; r-- {
		switch count[r] {
		case 4:
			four = r
		case 3:
			if three == -1 {
				three = r
			} else {
				pairs = append(pairs, r)
			}
		case 2:
			pairs = append(pairs, r)
		}
	}
	if four >= 0 {
		return handScore(7, four, topRanks(ranks&^(1<<four), 1)[0])
	}
	if three >= 0 && len(pairs) > 0 {
		return handScore(6, three, pairs[0])
	}
	if flush != 0 {
		return handScore(5, topRanks(flush, 5)...)
	}
	if high := straight(ranks); high >= 0 {
		return handScore(4, high)
	}
	if three >= 0 {
		return handScore(3, append([]int{three}, topRanks(ranks&^(1<<three), 2)...)...)
	}
	if len(pairs) > 1 {
		secondPair = pairs[1]
		return handScore(2, pairs[0], secondPair, topRanks(ranks&^(1<<pairs[0]|1<<secondPair), 1)[0])
	}
	if len(pairs) == 1 {
		return handScore(1, append(pairs, topRanks(ranks&^(1<<pairs[0]), 3)...)...)
	}
	return handScore(0, topRanks(ranks, 5)...)
}

func nRanks(mask uint16) int {
	n := 0
	for mask != 0 {
		mask &= mask - 1
		n++
	}
	return n
}

func straight(mask uint16) int {
	for r := 12; r >= 4; r-- {
		if mask>>(r-4)&31 == 31 {
			return r
		}
	}
	if mask&0x100f == 0x100f {
		return 3 // Ace through five.
	}
	return -1
}

func topRanks(mask uint16, n int) []int {
	rs := make([]int, 0, n)
	for r := 12; r >= 0 && len(rs) < n; r-- {
		if mask&(1<<r) != 0 {
			rs = append(rs, r)
		}
	}
	return rs
}

func handScore(category int, ranks ...int) uint32 {
	score := uint32(category) << 20
	for i, r := range ranks {
		score |= uint32(r) << (16 - 4*i)
	}
	return score
}
