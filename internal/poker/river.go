package poker

import (
	"errors"
	"fmt"
)

var (
	ErrRiverOffGrid   = errors.New("river prefix has an action outside the abstraction")
	ErrRiverNodeLimit = errors.New("river tree exceeds node budget")
)

type RiverStep struct {
	state  State // hidden holes discarded; Observation reveals only this street.
	Player int   // 0 = root actor, 1 = the other live seat.
	Slot   int
	Legal  uint8
}

func (s RiverStep) Street() int { return s.state.Street }

func (s RiverStep) WithHand(cards [2]Card) State {
	out := s.state
	out.holes[out.Actor] = cards
	return out
}

type RiverPublic struct {
	root   State
	seats  [2]int
	Board  [5]Card
	Prefix []RiverStep
}

func (s State) IsHeadsUpRiver() bool { return !s.Terminal() && s.Street == 3 && s.Active() == 2 }

func (s State) OwnHole() [2]Card { return s.holes[s.Actor] }

func (s State) ActorHasActed() bool { return !s.Terminal() && s.actedAt[s.Actor] >= 0 }

// RiverPublic reconstructs the betting prefix starting from public stacks,
// positions, and visible cards. No actual hole or original seed is copied.
func (s State) RiverPublic() (RiverPublic, error) {
	if !s.IsHeadsUpRiver() {
		return RiverPublic{}, fmt.Errorf("only tournament HU river decisions are supported")
	}
	v := RiverPublic{Board: s.board, seats: [2]int{s.Actor, s.nextLive((s.Actor + 1) % Seats)}}
	r := State{rules: s.rules, Hand: s.Hand - 1, Clock: s.HandStart, Actor: -1}
	for i, p := range s.Players {
		r.Players[i] = Player{Stack: p.Stack + p.Paid, Finish: p.Finish}
	}
	r.beginHand(s.Button)
	r.holes, r.board = [Seats][2]Card{}, v.Board
	r.advance((r.BB + 1) % Seats)
	for _, e := range s.history {
		if r.Terminal() || r.Hand != s.Hand || r.Actor != e.Seat || r.Street != e.Street {
			return RiverPublic{}, fmt.Errorf("cannot reconstruct river prefix")
		}
		a := Action{Kind: e.Kind}
		if a.Kind == Raise {
			a.To = e.To
		}
		grid, mask := r.Grid()
		slot := -1
		for i, g := range grid {
			if mask&(1<<i) != 0 && g == a {
				slot = i
				break
			}
		}
		if slot < 0 {
			return RiverPublic{}, ErrRiverOffGrid
		}
		p := 0
		if r.Actor == v.seats[1] {
			p = 1
		}
		v.Prefix = append(v.Prefix, RiverStep{r, p, slot, mask})
		var err error
		r, err = r.Next(a)
		if err != nil {
			return RiverPublic{}, err
		}
	}
	if r.Hand != s.Hand || r.Actor != s.Actor || r.Street != 3 || r.Level != s.Level || r.Clock != s.Clock ||
		r.Players != s.Players || r.Bet != s.Bet || r.LastFullRaise != s.LastFullRaise ||
		r.pending != s.pending || r.actedAt != s.actedAt {
		return RiverPublic{}, fmt.Errorf("reconstructed river differs from simulator")
	}
	v.root = r
	return v, nil
}

const (
	Lose = iota
	Tie
	Win
)

type RiverNode struct {
	Player  int // -1 at a leaf; otherwise 0 (root seat) or 1.
	Child   [ActionCount]int
	Legal   uint8
	Payoffs [2][3]float64 // indexed by player and that player's result.
}

// Tree uses the same action abstraction as the policy. Its leaves stop
// before any new hand (or deck) and use centered stack share as utility.
func (v RiverPublic) Tree(limit int) ([]RiverNode, error) {
	var nodes []RiverNode
	var visit func(State, bool) (int, error)
	visit = func(s State, terminal bool) (int, error) {
		if len(nodes) >= limit {
			return -1, ErrRiverNodeLimit
		}
		id := len(nodes)
		nodes = append(nodes, RiverNode{})
		if terminal {
			nodes[id] = RiverNode{Player: -1, Payoffs: v.payoffs(s)}
			return id, nil
		}
		grid, mask := s.Grid()
		node := RiverNode{Legal: mask}
		if s.Actor == v.seats[1] {
			node.Player = 1
		}
		for slot, a := range grid {
			if mask&(1<<slot) == 0 {
				continue
			}
			next, err := s.apply(a)
			if err != nil {
				return -1, err
			}
			next.Actor = next.nextDecision((s.Actor+1)%Seats, next.inHand(), next.canAct())
			child, err := visit(next, next.Actor < 0)
			if err != nil {
				return -1, err
			}
			node.Child[slot] = child
		}
		nodes[id] = node
		return id, nil
	}
	if _, err := visit(v.root, false); err != nil {
		return nil, err
	}
	return nodes, nil
}

func (v RiverPublic) payoffs(s State) (out [2][3]float64) {
	var paid [Seats]int
	for i, p := range s.Players {
		paid[i] = p.Paid
	}
	total := float64(s.rules.TotalChips())
	for outcome := Lose; outcome <= Win; outcome++ {
		var rank [Seats]uint32
		if outcome == Win {
			rank[v.seats[0]] = 1
		} else if outcome == Lose {
			rank[v.seats[1]] = 1
		}
		gains := settlePots(paid, s.inHand(), rank, s.Button)
		u := float64(s.Players[v.seats[0]].Stack+gains[v.seats[0]])/total - 0.5
		out[0][outcome], out[1][Win-outcome] = u, -u
	}
	return out
}

// Payoffs exposes the settlement matrix for a public leaf. River evaluators
// score terminal states with it instead of the concrete deal.
func (v RiverPublic) Payoffs(s State) [2][3]float64 { return v.payoffs(s) }

// RiverClosingBranches contains no private cards or source deck. Different
// showdown outcomes can lead to different chip stacks and future blinds.
type RiverClosingBranches struct {
	Seat int
	Fold HUAfterRiver
	Call [3]HUAfterRiver // Lose, Tie, Win from Seat's perspective.
}

// ClosingBranches evaluates only fold and call. Raises may be legal too,
// but this forecast is not a comparison with those actions.
func (v RiverPublic) ClosingBranches() (RiverClosingBranches, bool, error) {
	var out RiverClosingBranches
	s := v.root
	if !s.IsHeadsUpRiver() {
		return out, false, fmt.Errorf("missing HU river root")
	}
	grid, mask := s.Grid()
	if mask&3 != 3 {
		return out, false, nil
	}
	var after [2]State
	for i := range after {
		next, err := s.apply(grid[i])
		if err != nil {
			return out, false, err
		}
		if next.nextDecision((s.Actor+1)%Seats, next.inHand(), next.canAct()) >= 0 {
			return out, false, nil
		}
		after[i] = next
	}
	out.Seat = s.Actor
	after[0].settleRanked(after[0].inHand(), [Seats]uint32{})
	out.Fold = *after[0].afterRiver()
	for result := Lose; result <= Win; result++ {
		next := after[1]
		var rank [Seats]uint32
		if result == Win {
			rank[v.seats[0]] = 1
		} else if result == Lose {
			rank[v.seats[1]] = 1
		}
		next.settleRanked(next.inHand(), rank)
		out.Call[result] = *next.afterRiver()
	}
	return out, true, nil
}
