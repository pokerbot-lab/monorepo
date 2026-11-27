package river

import (
	"slices"

	"pokerlab/internal/poker"
)

type hand struct {
	cards [2]poker.Card
	rank  uint32
}

// Both players use the same order. Having the same pair at an index is
// important: adding its weight back corrects double-counted blockers.
func handsOn(board [5]poker.Card) []hand {
	var dead uint64
	for _, c := range board {
		dead |= 1 << c
	}
	hands := make([]hand, 0, 1081)
	for a := poker.Card(0); a < 52; a++ {
		for b := a + 1; b < 52; b++ {
			if dead&(1<<a|1<<b) != 0 {
				continue
			}
			c := [7]poker.Card{a, b}
			copy(c[2:], board[:])
			hands = append(hands, hand{[2]poker.Card{a, b}, poker.Rank7(c)})
		}
	}
	slices.SortStableFunc(hands, func(a, b hand) int { return int(a.rank) - int(b.rank) })
	return hands
}

type mass struct {
	sum  float64
	card [52]float64
}

func (m *mass) add(h hand, w float64) {
	m.sum += w
	m.card[h.cards[0]] += w
	m.card[h.cards[1]] += w
}

func (m *mass) compatible(h hand, identical float64) float64 {
	return max(0, m.sum-m.card[h.cards[0]]-m.card[h.cards[1]]+identical)
}

func compatible(a, b hand) bool {
	return a.cards[0] != b.cards[0] && a.cards[0] != b.cards[1] &&
		a.cards[1] != b.cards[0] && a.cards[1] != b.cards[1]
}

// terminalValues produces the payoff weighted by the opponent's reach,
// not normalized equity. A rank sweep with per-card blocker tallies is
// linear in the number of combos rather than enumerating all hand pairs.
func terminalValues(hands []hand, opponent, out []float64, pay [3]float64) {
	var all mass
	for i, h := range hands {
		all.add(h, opponent[i])
	}
	if pay[0] == pay[1] && pay[1] == pay[2] {
		for i, h := range hands {
			out[i] = pay[0] * all.compatible(h, opponent[i])
		}
		return
	}
	var below mass
	for lo := 0; lo < len(hands); {
		hi := lo
		var equal mass
		for hi < len(hands) && hands[hi].rank == hands[lo].rank {
			equal.add(hands[hi], opponent[hi])
			hi++
		}
		for i := lo; i < hi; i++ {
			h := hands[i]
			won := below.compatible(h, 0)
			tied := equal.compatible(h, opponent[i])
			lost := max(0, all.compatible(h, opponent[i])-won-tied)
			out[i] = pay[poker.Win]*won + pay[poker.Tie]*tied + pay[poker.Lose]*lost
		}
		below.sum += equal.sum
		for i, w := range equal.card {
			below.card[i] += w
		}
		lo = hi
	}
}
