package poker

import (
	"fmt"
	"math/bits"
	"sort"
)

type Kind uint8

const (
	Fold Kind = iota
	CheckCall
	Raise
)

// To is the player's cumulative street contribution after the action.
// Only Raise uses To as an input; invocations of Fold and CheckCall use 0.
type Action struct {
	Kind Kind
	To   int
}

const ActionCount = 6

type Player struct {
	Stack, Paid, StreetPaid, Finish int
	Folded                          bool
}

type Event struct {
	Seat, Street, To, Added, Pot int
	Kind                         Kind
}

// State is a value suitable for forking. Its hidden cards, history and
// randomness are deliberately not exposed through Observation.
type State struct {
	Players               [Seats]Player
	Button, SB, BB, Actor int
	Hand, Street, Level   int
	Clock, HandStart      int
	Bet, LastFullRaise    int
	seed                  uint64
	startStack            int
	rules                 Rules
	holes                 [Seats][2]Card
	board                 [5]Card
	pending               uint8
	actedAt               [Seats]int
	history               []Event
}

func New(r Rules, seed uint64) State {
	return newAt(r, seed, startingStacks(r), 0)
}

// NewWithStack starts a tournament where every seat begins with the given
// stack. The spin pools mix 300 and 500 chips, so the fixed rule stack is not
// enough.
func NewWithStack(r Rules, seed uint64, stack int) State {
	var stacks [Seats]int
	for i := 0; i < r.PlayersAtStart(); i++ {
		stacks[i] = stack
	}
	s := newAt(r, seed, stacks, 0)
	s.startStack = stack
	return s
}

// WithHole replaces the acting seat's private cards. The collector uses it to
// rebuild a decision from a sampled particle without copying the original deal.
func (s State) WithHole(cards [2]Card) State {
	if s.Actor >= 0 && s.Actor < Seats {
		s.holes[s.Actor] = cards
	}
	return s
}

// Hole exposes a seat's private cards. The collector simulates the deal, so the
// true opponent hand is known and can serve as particle zero.
func (s State) Hole(seat int) [2]Card {
	if seat < 0 || seat >= Seats {
		return [2]Card{}
	}
	return s.holes[seat]
}

func startingStacks(r Rules) (stacks [Seats]int) {
	for i := range r.PlayersAtStart() {
		stacks[i] = r.StartingStack
	}
	return stacks
}

// NewHeadsUp initializes a separate HU benchmark, not a tournament reset.
func NewHeadsUp(r Rules, seed uint64, stack int, level int) State {
	return newAtHand(r, seed, [Seats]int{stack, r.TotalChips() - stack, 0}, level*r.LevelSeconds, level*r.LevelHands)
}

func newAt(r Rules, seed uint64, stacks [Seats]int, clock int) State {
	return newAtHand(r, seed, stacks, clock, 0)
}

func newAtHand(r Rules, seed uint64, stacks [Seats]int, clock, played int) State {
	s := newAtHandStart(r, seed, stacks, clock, played)
	s.advance((s.BB + 1) % Seats)
	return s
}

func newAtHandStart(r Rules, seed uint64, stacks [Seats]int, clock, played int) State {
	s := State{seed: seed, rules: r, Actor: -1, Clock: clock, Hand: played, startStack: r.StartingStack}
	for i, n := range stacks {
		s.Players[i].Stack = n
		if n == 0 {
			s.Players[i].Finish = Seats
		}
	}
	s.beginHand(int(Seed(seed, 2) % Seats))
	return s
}

func (s State) Terminal() bool { return s.Actor < 0 }

func (s State) Winner() int {
	for i, p := range s.Players {
		if p.Finish == 1 {
			return i
		}
	}
	return -1
}

func (s State) Active() int {
	n := 0
	for _, p := range s.Players {
		if p.Finish == 0 {
			n++
		}
	}
	return n
}

func (s State) Pot() int {
	return s.Players[0].Paid + s.Players[1].Paid + s.Players[2].Paid
}

func (s State) ToCall() int {
	p := s.Players[s.Actor]
	return min(p.Stack, max(0, s.Bet-p.StreetPaid))
}

func (s State) raiseBounds() (low, high int, allowed bool) {
	if s.Terminal() || bits.OnesCount8(s.canAct()) < 2 {
		return 0, 0, false
	}
	i := s.Actor
	p := s.Players[i]
	high = p.StreetPaid + p.Stack
	if high <= s.Bet || (s.actedAt[i] >= 0 && s.Bet-s.actedAt[i] < s.LastFullRaise) {
		return 0, 0, false
	}
	return s.Bet + s.LastFullRaise, high, true
}

func (s State) IsLegal(a Action) bool {
	if s.Terminal() {
		return false
	}
	switch a.Kind {
	case Fold:
		return a.To == 0 && s.ToCall() > 0
	case CheckCall:
		return a.To == 0
	case Raise:
		low, high, ok := s.raiseBounds()
		return ok && a.To <= high && (a.To >= low || a.To == high)
	default:
		return false
	}
}

// Grid is the six-action abstraction. Sizes too small for a full raise are
// masked, except a genuine short all-in. Equal raises are represented once.
func (s State) Grid() (grid [ActionCount]Action, mask uint8) {
	if s.Terminal() {
		return grid, 0
	}
	grid[0], grid[1] = Action{Kind: Fold}, Action{Kind: CheckCall}
	mask = 1 << 1
	if s.ToCall() > 0 {
		mask |= 1
	}
	low, high, canRaise := s.raiseBounds()
	if !canRaise {
		return grid, mask
	}
	afterCall := s.Pot() + s.ToCall()
	sizes := [4]int{low, s.Bet + (afterCall+1)/2, s.Bet + afterCall, high}
	for i, to := range sizes {
		if i != 3 && to >= high {
			// Reserve stack-sized raises for the all-in slot.
			continue
		}
		a := Action{Kind: Raise, To: to}
		if !s.IsLegal(a) {
			continue
		}
		duplicate := false
		for j := 2; j < i+2; j++ {
			if mask&(1<<j) != 0 && grid[j] == a {
				duplicate = true
			}
		}
		if !duplicate {
			grid[i+2], mask = a, mask|(1<<(i+2))
		}
	}
	return grid, mask
}

func (s State) Next(a Action) (State, error) {
	next, err := s.apply(a)
	if err != nil {
		return s, err
	}
	next.advance((s.Actor + 1) % Seats)
	return next, nil
}

// NextInHand stops at the settled pot. In particular no blinds are posted
// and no cards are drawn for the following hand, even if the tournament lives.
func (s State) NextInHand(a Action) (State, error) {
	next, err := s.apply(a)
	if err == nil {
		next.advanceHand((s.Actor + 1) % Seats)
	}
	return next, err
}

// NextInHandRunouts is NextInHand with cheap variance reduction for all-in
// showdowns. When the action closes the hand before the river, it averages
// the seat's final stack over independent completions of the unseen board.
// It reports whether the hand settled and the averaged final stack.
func (s State) NextInHandRunouts(a Action, seat, trials int, seed uint64) (State, float64, bool, error) {
	next, err := s.apply(a)
	if err != nil {
		return s, 0, false, err
	}
	if trials < 1 {
		trials = 1
	}
	var avg float64
	var settled bool
	next.advanceHandHook((s.Actor+1)%Seats, func(st *State, contenders uint8) {
		settled = true
		if trials > 1 && st.Street < 3 && bits.OnesCount8(contenders) > 1 {
			var sum float64
			for t := 0; t < trials; t++ {
				c := *st
				c.fillRunoutBoard(seed, t, contenders)
				c.settle(contenders)
				sum += float64(c.Players[seat].Stack)
			}
			avg = sum / float64(trials)
			st.settle(contenders)
			return
		}
		st.settle(contenders)
		avg = float64(st.Players[seat].Stack)
	})
	return next, avg, settled, nil
}

// NextInHandRunoutStacks is NextInHandRunouts that also returns the final stack
// of every seat for each sampled runout, so a value network can be evaluated per
// board instead of on an averaged chip number.
func (s State) NextInHandRunoutStacks(a Action, trials int, seed uint64) (State, [][Seats]int, bool, error) {
	next, err := s.apply(a)
	if err != nil {
		return s, nil, false, err
	}
	if trials < 1 {
		trials = 1
	}
	var stacks [][Seats]int
	var settled bool
	next.advanceHandHook((s.Actor+1)%Seats, func(st *State, contenders uint8) {
		settled = true
		if trials > 1 && st.Street < 3 && bits.OnesCount8(contenders) > 1 {
			for t := 0; t < trials; t++ {
				c := *st
				c.fillRunoutBoard(seed, t, contenders)
				c.settle(contenders)
				var row [Seats]int
				for i := range c.Players {
					row[i] = c.Players[i].Stack
				}
				stacks = append(stacks, row)
			}
		}
		st.settle(contenders)
		if len(stacks) == 0 {
			var row [Seats]int
			for i := range st.Players {
				row[i] = st.Players[i].Stack
			}
			stacks = append(stacks, row)
		}
	})
	return next, stacks, settled, nil
}

// NextInHandExactTurn settles the hand and, when the action ends it on the
// turn, averages the chip result over every remaining river card instead of
// sampling runouts. Returns the number of enumerated boards, or 0 when the
// hand did not settle on the turn.
func (s State) NextInHandExactTurn(a Action, seat int) (State, float64, bool, int, error) {
	next, err := s.apply(a)
	if err != nil {
		return s, 0, false, 0, err
	}
	var avg float64
	var settled bool
	var boards int
	next.advanceHandHook((s.Actor+1)%Seats, func(st *State, contenders uint8) {
		settled = true
		if st.Street == 2 && bits.OnesCount8(contenders) > 1 {
			var used [52]bool
			for i := range st.Players {
				used[st.holes[i][0]] = true
				used[st.holes[i][1]] = true
			}
			for i := 0; i < 4; i++ {
				used[st.board[i]] = true
			}
			board := st.board
			var sum float64
			count := 0
			for c := Card(0); c < 52; c++ {
				if used[c] {
					continue
				}
				st.board = board
				st.board[4] = c
				cst := *st
				cst.settle(contenders)
				sum += float64(cst.Players[seat].Stack)
				count++
			}
			st.board = board
			if count > 0 {
				boards = count
				avg = sum / float64(count)
			}
		}
		st.settle(contenders)
		if boards == 0 {
			avg = float64(st.Players[seat].Stack)
		}
	})
	return next, avg, settled, boards, nil
}

// fillRunoutBoard replaces only cards not yet visible on the board. Hole
// cards stay fixed, so this averages the runout rather than the deal.
func (s *State) fillRunoutBoard(seed uint64, trial int, contenders uint8) {
	n := [4]int{0, 3, 4, 5}[s.Street]
	var used [52]bool
	for i := range s.Players {
		used[s.holes[i][0]] = true
		used[s.holes[i][1]] = true
	}
	for i := 0; i < n; i++ {
		used[s.board[i]] = true
	}
	var remaining [52]Card
	count := 0
	for c := Card(0); c < 52; c++ {
		if !used[c] {
			remaining[count] = c
			count++
		}
	}
	r := RNG(Seed(seed, 991, uint64(trial)))
	r.Shuffle(count, func(i, j int) { remaining[i], remaining[j] = remaining[j], remaining[i] })
	for i := n; i < 5; i++ {
		s.board[i] = remaining[i-n]
	}
}

// apply updates only betting state, without dealing or settling a hand.
func (s State) apply(a Action) (State, error) {
	if !s.IsLegal(a) {
		return s, fmt.Errorf("illegal action %v for actor %d", a, s.Actor)
	}
	i := s.Actor
	p := &s.Players[i]
	paid := 0
	switch a.Kind {
	case Fold:
		p.Folded = true
	case CheckCall:
		paid = s.ToCall()
		s.pay(i, paid)
	case Raise:
		paid = a.To - p.StreetPaid
		s.pay(i, paid)
		if raise := a.To - s.Bet; raise >= s.LastFullRaise {
			s.LastFullRaise = raise
		}
		s.Bet = a.To
		s.pending |= s.canAct()
	}
	s.actedAt[i] = s.Bet
	s.pending &^= 1 << i
	e := Event{Seat: i, Street: s.Street, To: p.StreetPaid, Added: paid, Pot: s.Pot(), Kind: a.Kind}
	// Do not mutate an ancestor's shared backing array.
	s.history = append(s.history[:len(s.history):len(s.history)], e)
	s.Clock += s.rules.ActionSeconds
	return s, nil
}

func (s *State) pay(i, n int) {
	p := &s.Players[i]
	p.Stack -= n
	p.Paid += n
	p.StreetPaid += n
}

func (s *State) beginHand(button int) {
	for i := range s.Players {
		p := &s.Players[i]
		p.Paid, p.StreetPaid, p.Folded = 0, 0, false
		s.actedAt[i] = -1
	}
	s.Hand++
	s.Street, s.history = 0, nil
	s.HandStart = s.Clock
	s.Level = s.rules.levelAt(s.Hand, s.Clock)
	s.Button = s.nextLive(button)
	if s.Active() == 2 {
		s.SB = s.Button
	} else {
		s.SB = s.nextLive((s.Button + 1) % Seats)
	}
	s.BB = s.nextLive((s.SB + 1) % Seats)
	blinds := s.rules.Levels[s.Level]
	s.pay(s.SB, min(blinds[0], s.Players[s.SB].Stack))
	s.pay(s.BB, min(blinds[1], s.Players[s.BB].Stack))
	s.Bet, s.LastFullRaise = blinds[1], blinds[1]
	s.pending = s.canAct()
	d := deck(s.seed, s.Hand)
	for i := range s.holes {
		s.holes[i] = [2]Card{d[2*i], d[2*i+1]}
	}
	copy(s.board[:], d[6:11])
}

// ForkFutureDeals is a simulator-only diagnostic operation. Keep the
// complete current hand and its deal; subsequent hands use a fresh seed.
func (s State) ForkFutureDeals(seed uint64) State {
	s.seed = seed
	return s
}

func (s State) nextLive(from int) int {
	for j := range Seats {
		i := (from + j) % Seats
		if s.Players[i].Finish == 0 {
			return i
		}
	}
	panic("no live seats")
}

func (s State) inHand() (mask uint8) {
	for i, p := range s.Players {
		if p.Finish == 0 && !p.Folded {
			mask |= 1 << i
		}
	}
	return mask
}

func (s State) canAct() uint8 {
	mask := s.inHand()
	for i, p := range s.Players {
		if p.Stack == 0 {
			mask &^= 1 << i
		}
	}
	return mask
}

func (s *State) advance(from int) {
	for {
		if !s.advanceHand(from) {
			return
		}
		if !s.beginFollowingHand() {
			return
		}
		from = (s.BB + 1) % Seats
	}
}

func (s *State) beginFollowingHand() bool {
	if s.Active() == 1 {
		s.Players[s.nextLive(0)].Finish = 1
		return false
	}
	button := s.nextHandButton()
	s.Clock += s.rules.HandOverheadSeconds
	s.beginHand(button)
	return true
}

// ResumeAfterHand bridges a settled NextInHand result to the next decision,
// or to the tournament terminal. It resolves any forced, no-decision hands
// with the same engine as Next and never changes the supplied leaf.
func (s State) ResumeAfterHand() (State, error) {
	if !s.Terminal() || s.Hand < 1 || s.Pot() != 0 {
		return s, fmt.Errorf("tournament continuation needs a settled hand")
	}
	if s.Winner() != -1 {
		return s, nil
	}
	if s.Active() == 0 {
		return s, fmt.Errorf("settled hand has no live players or winner")
	}
	if s.beginFollowingHand() {
		s.advance((s.BB + 1) % Seats)
	}
	return s, nil
}

// advanceHand runs until a decision or a settlement, without crossing the
// hand boundary. Both tournament and hand-only play use the same rules.
func (s *State) advanceHand(from int) bool {
	return s.advanceHandHook(from, nil)
}

// advanceHandHook is advanceHand with an optional settlement hook. The hook
// receives the state just before settlement and must settle it.
func (s *State) advanceHandHook(from int, settle func(*State, uint8)) bool {
	for {
		contenders := s.inHand()
		can := s.canAct()
		if i := s.nextDecision(from, contenders, can); i >= 0 {
			s.Actor = i
			return false
		}
		if bits.OnesCount8(contenders) == 1 || bits.OnesCount8(can) < 2 || s.Street == 3 {
			if settle != nil {
				settle(s, contenders)
			} else {
				s.settle(contenders)
			}
			s.Actor = -1
			return true
		} else {
			s.Street++
			s.Bet, s.LastFullRaise = 0, s.rules.Levels[s.Level][1]
			for i := range s.Players {
				s.Players[i].StreetPaid, s.actedAt[i] = 0, -1
			}
			s.pending = can
			from = (s.Button + 1) % Seats
		}
	}
}

func (s State) nextHandButton() int {
	if s.Active() == 2 && s.Players[s.BB].Finish == 0 {
		// The previous BB is SB next, including on transition to HU.
		return s.BB
	}
	return s.nextLive((s.Button + 1) % Seats)
}

func (s *State) nextDecision(from int, contenders, can uint8) int {
	s.pending &= can
	if bits.OnesCount8(can) == 1 {
		// No side action versus all-ins; only the actual amount owed can
		// require a decision (also covers a short forced blind).
		i := bits.TrailingZeros8(can)
		s.Bet = 0
		for _, p := range s.Players {
			s.Bet = max(s.Bet, p.StreetPaid)
		}
		s.pending = 0
		if s.Players[i].StreetPaid < s.Bet {
			s.pending = can
		}
	}
	if bits.OnesCount8(contenders) > 1 {
		for j := range Seats {
			i := (from + j) % Seats
			if s.pending&(1<<i) != 0 {
				return i
			}
		}
	}
	return -1
}

func (s *State) settle(contenders uint8) {
	var ranks [Seats]uint32
	for i := range s.Players {
		if contenders&(1<<i) != 0 && bits.OnesCount8(contenders) > 1 {
			c := [7]Card{s.holes[i][0], s.holes[i][1]}
			copy(c[2:], s.board[:])
			ranks[i] = Rank7(c)
		}
	}
	s.settleRanked(contenders, ranks)
}

func (s *State) settleRanked(contenders uint8, ranks [Seats]uint32) {
	var paid, before [Seats]int
	for i, p := range s.Players {
		paid[i], before[i] = p.Paid, p.Stack+p.Paid
	}
	gains := settlePots(paid, contenders, ranks, s.Button)
	active := s.Active()
	var busted []int
	for i := range s.Players {
		p := &s.Players[i]
		p.Stack += gains[i]
		p.Paid, p.StreetPaid = 0, 0
		if p.Finish == 0 && p.Stack == 0 {
			busted = append(busted, i)
		}
	}
	sort.Slice(busted, func(a, b int) bool {
		i, j := busted[a], busted[b]
		if before[i] != before[j] {
			return before[i] < before[j] // Worst placing first.
		}
		return leftOf(s.Button, i) > leftOf(s.Button, j)
	})
	for i, seat := range busted {
		s.Players[seat].Finish = active - i
	}
}

func leftOf(button, seat int) int { return (seat - button - 1 + Seats) % Seats }

func settlePots(paid [Seats]int, contenders uint8, ranks [Seats]uint32, button int) (gain [Seats]int) {
	levels := paid
	sort.Ints(levels[:])
	prev := 0
	for _, level := range levels {
		if level <= prev {
			continue
		}
		var funded, winners uint8
		var best uint32
		for i, n := range paid {
			if n < level {
				continue
			}
			funded |= 1 << i
			if contenders&(1<<i) != 0 {
				if ranks[i] > best {
					best, winners = ranks[i], 0
				}
				if ranks[i] == best {
					winners |= 1 << i
				}
			}
		}
		chips := (level - prev) * bits.OnesCount8(funded)
		prev = level
		if bits.OnesCount8(funded) == 1 {
			// Unmatched excess is returned, not won at showdown.
			gain[bits.TrailingZeros8(funded)] += chips
			continue
		}
		n := bits.OnesCount8(winners)
		if n == 0 {
			panic("pot with no eligible player")
		}
		extra := chips % n
		for j := range Seats {
			i := (button + 1 + j) % Seats
			if winners&(1<<i) != 0 {
				gain[i] += chips / n
				if extra > 0 {
					gain[i]++
					extra--
				}
			}
		}
	}
	return gain
}
