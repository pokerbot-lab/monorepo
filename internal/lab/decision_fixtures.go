package lab

import (
	"fmt"
	"strings"

	poker "github.com/pokerbot-lab/poker-core/game"
)

type decisionFixture struct {
	id, rangeLabel string
	state          poker.State
	hero           int
	stacks         [poker.Seats]int
	holes          [poker.Seats][2]poker.Card
	board          [5]poker.Card
	slots          []int
	values, bluffs [][2]poker.Card
	expected       int
	hard           bool // Prespecified >=95% action mass target.
}

func auditCards(text string, out []poker.Card) error {
	tokens := strings.Fields(text)
	if len(tokens) != len(out) {
		return fmt.Errorf("incorrect audit deal length: %q", text)
	}
	for i, t := range tokens {
		if len(t) != 2 {
			return fmt.Errorf("bad audit card: %q", t)
		}
		r, s := strings.IndexByte("23456789TJQKA", t[0]), strings.IndexByte("cdhs", t[1])
		if r < 0 || s < 0 {
			return fmt.Errorf("bad audit card: %q", t)
		}
		out[i] = poker.Card(13*s + r)
	}
	return nil
}

func auditCardNames(cards []poker.Card) []string {
	out := make([]string, len(cards))
	for i, c := range cards {
		out[i] = string([]byte{"23456789TJQKA"[c.Rank()], "cdhs"[c.Suit()]})
	}
	return out
}

// Enumerate combinations after card removal. The range is independent of the
// audited model. Verify the intended rank relation for every included hand.
func (f *decisionFixture) huRange(kind string) error {
	known := uint64(0)
	for _, c := range f.board {
		known |= 1 << c
	}
	for _, c := range f.holes[f.hero] {
		known |= 1 << c
	}
	rank := func(h [2]poker.Card) uint32 {
		var all [7]poker.Card
		copy(all[:], f.board[:])
		copy(all[5:], h[:])
		return poker.Rank7(all)
	}
	heroRank := rank(f.holes[f.hero])
	for a := poker.Card(0); a < 52; a++ {
		for b := a + 1; b < 52; b++ {
			if known&(1<<a|1<<b) != 0 {
				continue
			}
			h := [2]poker.Card{a, b}
			r := rank(h)
			// Rank7 stores the category in the high nibble of its 24-bit score.
			strong := r/(1<<20) >= 3
			switch {
			case kind == "any":
				if r >= heroRank {
					return fmt.Errorf("%s: hero is not strictly unbeatable", f.id)
				}
				f.values = append(f.values, h)
			case strong:
				if r <= heroRank {
					return fmt.Errorf("%s: value range does not always beat hero", f.id)
				}
				f.values = append(f.values, h)
			case kind == "mixed" && a.Rank() >= 1 && a.Rank() <= 3 &&
				b.Rank() >= 1 && b.Rank() <= 3 && a.Rank() != b.Rank():
				if r >= heroRank {
					return fmt.Errorf("%s: bluff range does not always lose", f.id)
				}
				f.bluffs = append(f.bluffs, h)
			}
		}
	}
	if len(f.values) == 0 || kind == "mixed" && len(f.bluffs) == 0 {
		return fmt.Errorf("%s: empty scripted range", f.id)
	}
	f.holes[1] = f.values[0] // Placeholder; every sampled world supplies a fresh rival hand.
	return nil
}

func decisionFixtures(r poker.Rules) ([]decisionFixture, error) {
	const strong = "uniform among all legal combinations making trips or better"
	passive := []int{1, 1, 1, 1, 1, 1, 5}
	builtPot := []int{4, 1, 4, 1, 1, 1, 5}
	var fixtures []decisionFixture
	add := func(f decisionFixture, hand, clock int, board, hole, r1, r2, kind string) error {
		if err := auditCards(board, f.board[:]); err != nil {
			return err
		}
		if err := auditCards(hole, f.holes[f.hero][:]); err != nil {
			return err
		}
		if kind != "" {
			if err := f.huRange(kind); err != nil {
				return err
			}
		} else if err := auditCards(r1, f.holes[(f.hero+1)%3][:]); err != nil {
			return err
		} else if err := auditCards(r2, f.holes[(f.hero+2)%3][:]); err != nil {
			return err
		}
		s, err := poker.NewDecisionAuditHand(r, f.stacks, hand, 0, clock, f.holes, f.board)
		if err != nil {
			return fmt.Errorf("%s: %w", f.id, err)
		}
		for n, slot := range f.slots {
			grid, mask := s.Grid()
			if mask&(1<<slot) == 0 {
				return fmt.Errorf("%s: illegal prefix action %d at step %d (mask %06b)", f.id, slot, n, mask)
			}
			s, err = s.NextInHand(grid[slot])
			if err != nil {
				return err
			}
		}
		_, mask := s.Grid()
		if s.Actor != f.hero || s.Street != 3 || mask&(1<<f.expected) == 0 ||
			(f.id != "side-pot-value-jam" && mask != 3) {
			return fmt.Errorf("%s: fixture did not reach the intended river decision", f.id)
		}
		f.state = s
		fixtures = append(fixtures, f)
		return nil
	}
	for i, tc := range []struct{ id, board, hand string }{
		{"nuts-ace-quads", "As Ad Ac 7h 2d", "Ah Kc"},
		{"nuts-royal", "As Ks Qs 7h 2d", "Js Ts"},
		{"nuts-straight-flush", "9s 8s 7s 2c 3h", "Js Ts"},
		{"nuts-seven-quads", "7h 7d 7c Ks 2h", "7s Ac"},
		{"nuts-ace-flush", "As 9s 5s 2d Kh", "Ks Qs"},
	} {
		err := add(decisionFixture{id: tc.id, rangeLabel: "all legal opponent combinations", stacks: [3]int{750, 750},
			slots: passive, expected: 1, hard: true},
			5+i, i*120, tc.board, tc.hand, "", "", "any")
		if err != nil {
			return nil, err
		}
	}
	for i, tc := range []struct{ id, board, hand string }{
		{"value-range-air", "Ac Kd 8h 6s 2d", "7c 3c"},
		{"value-range-underpair", "Ac Kd 8h 6s 2d", "9c 9d"},
		{"value-range-second-pair", "Ad Ks 9h 6c 2d", "Kc Qc"},
		{"value-range-top-pair", "As 8d 7h 6c 2s", "Ah Jd"},
	} {
		err := add(decisionFixture{id: tc.id, rangeLabel: strong, stacks: [3]int{750, 750},
			slots: passive, expected: 0, hard: true},
			6+i, i*120, tc.board, tc.hand, "", "", "strong")
		if err != nil {
			return nil, err
		}
	}
	for _, tc := range []struct {
		id       string
		villain  int
		expected int
	}{{"price-cheap", 200, 1}, {"price-expensive", 750, 0}} {
		err := add(decisionFixture{id: tc.id, rangeLabel: "75% trips+; 25% unpaired 3/4/5, uniform within groups",
			stacks: [3]int{1500 - tc.villain, tc.villain}, slots: builtPot, expected: tc.expected},
			7, 0, "As Kd 9c 6h 2s", "9d 8d", "", "", "mixed")
		if err != nil {
			return nil, err
		}
	}
	for _, tc := range []struct {
		id, hand string
		expected int
	}{{"side-pot-save", "Ad 3d", 0}, {"side-pot-win-side", "Kd Kh", 1}} {
		err := add(decisionFixture{id: tc.id, rangeLabel: "fixed short-seat straight and deep-seat set",
			stacks: [3]int{700, 100, 700}, slots: []int{2, 1, 1, 5, 1, 1, 1, 1, 5},
			expected: tc.expected, hard: true}, 4, 120, "2c 7d 8h 9s Kc", tc.hand, "Ts Jd", "9d 9h", "")
		if err != nil {
			return nil, err
		}
	}
	err := add(decisionFixture{id: "side-pot-value-jam", rangeLabel: "fixed short-seat straight and deep-seat set; deep seat check/calls",
		hero: 2, stacks: [3]int{700, 100, 700}, slots: []int{2, 1, 1, 5, 1, 1, 1, 1}, expected: 5},
		4, 120, "2c 7d 8h 9s Kc", "Kd Kh", "9d 9h", "Ts Jd", "")
	return fixtures, err
}
