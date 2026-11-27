package poker

import (
	"errors"
	"fmt"
)

var ErrSearchOffGrid = errors.New("search prefix has an action outside the abstraction")

type SearchStep struct {
	state State
	Seat  int
	Slot  int
	Legal uint8
}

// WithHand supplies only this actor's hypothetical cards and the board
// visible before the observed action. Use it for likelihood inference.
func (s SearchStep) WithHand(hand [2]Card) State {
	out := s.state
	out.holes[s.Seat] = hand
	return out
}

// SearchView has no original opponent cards, future board or simulator seed.
// Only World produces a playable state, after sampling the unknown cards.
type SearchView struct {
	root  State
	board []Card
	hero  [2]Card
	steps []SearchStep
	live  uint8
}

func (v SearchView) Hero() int                          { return v.root.Actor }
func (v SearchView) HeroHand() [2]Card                  { return v.hero }
func (v SearchView) Board() []Card                      { return append([]Card(nil), v.board...) }
func (v SearchView) Prefix() []SearchStep               { return append([]SearchStep(nil), v.steps...) }
func (v SearchView) LiveSeats() uint8                   { return v.live }
func (v SearchView) Grid() ([ActionCount]Action, uint8) { return v.root.Grid() }

// Decision is an observation-only state for the original actor.
func (v SearchView) Decision() State {
	r := v.root
	r.holes[r.Actor] = v.hero
	return r
}

func (s State) SearchPublic() (SearchView, error) {
	if s.Terminal() || s.Active() < 2 {
		return SearchView{}, fmt.Errorf("search requires a live tournament decision")
	}
	n := [4]int{0, 3, 4, 5}[s.Street]
	v := SearchView{hero: s.OwnHole(), board: append([]Card(nil), s.board[:n]...)}
	r := State{rules: s.rules, Hand: s.Hand - 1, Clock: s.HandStart, Actor: -1}
	for i, p := range s.Players {
		r.Players[i] = Player{Stack: p.Stack + p.Paid, Finish: p.Finish}
		if p.Finish == 0 {
			v.live |= 1 << i
		}
	}
	r.beginHand(s.Button)
	r.holes, r.board = [Seats][2]Card{}, [5]Card{}
	copy(r.board[:], v.board)
	r.advance((r.BB + 1) % Seats)
	for _, e := range s.history {
		if r.Hand != s.Hand || r.Actor != e.Seat || r.Street != e.Street {
			return SearchView{}, fmt.Errorf("cannot reconstruct search prefix")
		}
		a := Action{Kind: e.Kind}
		if a.Kind == Raise {
			a.To = e.To
		}
		grid, mask := r.Grid()
		slot := -1
		for i, candidate := range grid {
			if mask&(1<<i) != 0 && a == candidate {
				slot = i
				break
			}
		}
		if slot == -1 {
			return SearchView{}, ErrSearchOffGrid
		}
		step := r
		clear(step.board[[4]int{0, 3, 4, 5}[r.Street]:])
		v.steps = append(v.steps, SearchStep{step, r.Actor, slot, mask})
		var err error
		r, err = r.Next(a)
		if err != nil {
			return SearchView{}, err
		}
	}
	if r.Hand != s.Hand || r.Actor != s.Actor || r.Street != s.Street || r.Level != s.Level || r.Clock != s.Clock ||
		r.HandStart != s.HandStart || r.Button != s.Button || r.SB != s.SB || r.BB != s.BB ||
		r.Players != s.Players || r.Bet != s.Bet || r.LastFullRaise != s.LastFullRaise ||
		r.pending != s.pending || r.actedAt != s.actedAt {
		return SearchView{}, fmt.Errorf("reconstructed search root differs from simulator")
	}
	v.root = r
	return v, nil
}

// World preserves the visible board and hero hand, validates jointly dealt
// rival hands (including folded seats) and samples all future cards anew.
func (v SearchView) World(rivals [Seats][2]Card, seed uint64) (State, error) {
	s := v.root
	s.seed = Seed(seed, 1)
	s.holes = [Seats][2]Card{}
	var used uint64
	add := func(c Card) bool {
		if c >= 52 || used&(uint64(1)<<c) != 0 {
			return false
		}
		used |= uint64(1) << c
		return true
	}
	for _, c := range v.board {
		if !add(c) {
			return State{}, fmt.Errorf("invalid search board")
		}
	}
	rivals[s.Actor] = v.hero
	for i, hand := range rivals {
		if v.live&(1<<i) == 0 {
			continue
		}
		if !add(hand[0]) || !add(hand[1]) {
			return State{}, fmt.Errorf("incompatible search hands")
		}
		s.holes[i] = hand
	}
	r := RNG(Seed(seed, 2))
	var remaining [52]Card
	n := 0
	for c := Card(0); c < 52; c++ {
		if used&(uint64(1)<<c) == 0 {
			remaining[n] = c
			n++
		}
	}
	for i := len(v.board); i < len(s.board); i++ {
		j := r.IntN(n)
		s.board[i] = remaining[j]
		n--
		remaining[j] = remaining[n]
	}
	return s, nil
}
