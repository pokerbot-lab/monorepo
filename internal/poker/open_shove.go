package poker

import (
	"math/bits"
	"sync"
)

// OpenShoveDelta returns call minus fold, in chips, only at the BB response
// to an inherited-HU SB open jam. This is a label, never an actor input.
func (s State) OpenShoveDelta() (float64, bool) {
	if s.rules.PlayersAtStart() != 3 || s.Street != 0 || s.Active() != 2 || s.Actor != s.BB || len(s.history) != 1 ||
		s.history[0].Seat != s.SB || s.history[0].Kind != Raise || s.Players[s.SB].Stack != 0 || s.ToCall() == 0 {
		return 0, false
	}
	call := s.ToCall()
	pot := 2 * min(s.Players[s.BB].Paid+call, s.Players[s.SB].Paid)
	return preflopShare(s.holes[s.BB], s.holes[s.SB])*float64(pot) - float64(call), true
}

// Only 48 choose 5 boards survive the four known blockers. Ignore the
// simulated future board and the eliminated seat's private cards.
const preflopBoards = 1712304

type equityBoard struct {
	cards            uint64
	ranks, flushMask uint16
	suit             uint8 // If the board has <3 of any suit, flushMask is zero.
}

type equityTables struct {
	boards []equityBoard
	rank   [13 * 13][]uint32
	flush  [8192]uint32
}

var allBoards = sync.OnceValue(func() *equityTables {
	t := &equityTables{boards: make([]equityBoard, 0, 2598960)}
	for mask := range t.flush {
		if bits.OnesCount16(uint16(mask)) >= 5 {
			if hi := straight(uint16(mask)); hi >= 0 {
				t.flush[mask] = handScore(8, hi)
			} else {
				t.flush[mask] = handScore(5, topRanks(uint16(mask), 5)...)
			}
		}
	}
	// Deal in rank-major order so each board's rank key is already sorted.
	index := map[int]uint16{}
	var visit func(int, int, int, uint64, [4]uint16, [7]Card)
	visit = func(n, lo, key int, used uint64, suits [4]uint16, cards [7]Card) {
		if n < 5 {
			for i := lo; i <= 52-(5-n); i++ {
				r, s := i/4, i%4
				ss := suits
				ss[s] |= 1 << r
				cards[n] = Card((n%4)*13 + r) // rank-only oracle: never a flush
				visit(n+1, i+1, key*13+r, used|(uint64(1)<<(s*13+r)), ss, cards)
			}
			return
		}
		id, ok := index[key]
		if !ok {
			id = uint16(len(index))
			index[key] = id
			for a := 0; a < 13; a++ {
				for b := a; b < 13; b++ {
					cards[5], cards[6] = Card(13+a), Card(26+b)
					i := 13*a + b
					t.rank[i] = append(t.rank[i], Rank7(cards))
				}
			}
		}
		row := equityBoard{cards: used, ranks: id}
		for s, m := range suits {
			if bits.OnesCount16(m) >= 3 {
				row.suit, row.flushMask = uint8(s), m
				break
			}
		}
		t.boards = append(t.boards, row)
	}
	visit(0, 0, 0, 0, [4]uint16{}, [7]Card{})
	return t
})

var shares sync.Map // [4]Card (suit canonical, ordered hands) -> doubled wins

func preflopShare(hero, opp [2]Card) float64 {
	var best [4]Card
	best[0] = 52
	for _, p := range suitPermutations {
		enc := func(c Card) Card { return Card(int(p[c.Suit()])*13 + c.Rank()) }
		a, b, c, d := enc(hero[0]), enc(hero[1]), enc(opp[0]), enc(opp[1])
		k := [4]Card{min(a, b), max(a, b), min(c, d), max(c, d)}
		for i := range k {
			if k[i] < best[i] {
				best = k
				break
			}
			if k[i] > best[i] {
				break
			}
		}
	}
	if v, ok := shares.Load(best); ok {
		return float64(v.(int)) / (2 * preflopBoards)
	}
	t := allBoards()
	var dead uint64
	var hs, vs [4]uint16
	for i, c := range best {
		dead |= uint64(1) << c
		if i < 2 {
			hs[c.Suit()] |= 1 << c.Rank()
		} else {
			vs[c.Suit()] |= 1 << c.Rank()
		}
	}
	rankID := func(a, b Card) int { return 13*min(a.Rank(), b.Rank()) + max(a.Rank(), b.Rank()) }
	h, v := t.rank[rankID(best[0], best[1])], t.rank[rankID(best[2], best[3])]
	wins := 0
	for _, row := range t.boards {
		if row.cards&dead != 0 {
			continue
		}
		a, b := h[row.ranks], v[row.ranks]
		if m := row.flushMask; m != 0 {
			a = max(a, t.flush[m|hs[row.suit]])
			b = max(b, t.flush[m|vs[row.suit]])
		}
		if a > b {
			wins += 2
		} else if a == b {
			wins++
		}
	}
	shares.Store(best, wins)
	return float64(wins) / (2 * preflopBoards)
}
