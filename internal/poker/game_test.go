package poker

import (
	"math/bits"
	"reflect"
	"testing"

	"google.golang.org/protobuf/proto"
)

func rules(t *testing.T) Rules {
	t.Helper()
	r, err := LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func next(t *testing.T, s State, a Action) State {
	t.Helper()
	ns, err := s.Next(a)
	if err != nil {
		t.Fatal(err)
	}
	return ns
}

func TestPotLayers(t *testing.T) {
	cases := []struct {
		paid   [3]int
		in     uint8
		ranks  [3]uint32
		button int
		want   [3]int
	}{
		{[3]int{50, 120, 120}, 7, [3]uint32{9, 5, 7}, 0, [3]int{150, 0, 140}},
		{[3]int{51, 120, 120}, 6, [3]uint32{9, 7, 7}, 0, [3]int{0, 146, 145}},
		{[3]int{50, 120, 200}, 7, [3]uint32{9, 8, 7}, 0, [3]int{150, 140, 80}},
		{[3]int{20, 10, 0}, 1, [3]uint32{}, 2, [3]int{30, 0, 0}},
	}
	for _, c := range cases {
		if g := settlePots(c.paid, c.in, c.ranks, c.button); g != c.want {
			t.Fatalf("%v: got %v, want %v", c, g, c.want)
		}
	}
}

func TestDoubleElimination(t *testing.T) {
	s := State{Button: 0, board: [5]Card{0, 14, 28, 42, 5}, holes: [3][2]Card{{16, 22}, {2, 33}, {12, 25}}}
	s.Players = [3]Player{{Paid: 200}, {Paid: 200}, {Paid: 200, Stack: 100}}
	s.settle(7)
	if s.Players[1].Finish != 2 || s.Players[0].Finish != 3 || s.Players[2].Stack != 700 {
		t.Fatalf("tie-break or showdown failed: %+v", s.Players)
	}
}

func TestShortAllInDoesNotReopen(t *testing.T) {
	// A opens to 100, B goes all-in to 150, C calls. A can call/fold only.
	s := State{rules: rules(t), Hand: 1, Button: 0, SB: 1, BB: 2, Actor: 0,
		Bet: 20, LastFullRaise: 20, actedAt: [3]int{-1, -1, -1}, pending: 7,
		Players: [3]Player{{Stack: 700}, {Stack: 140, Paid: 10, StreetPaid: 10}, {Stack: 630, Paid: 20, StreetPaid: 20}}}
	s = next(t, s, Action{Kind: Raise, To: 100})
	s = next(t, s, Action{Kind: Raise, To: 150})
	if s.Actor != 2 || !s.IsLegal(Action{Kind: Raise, To: 230}) {
		t.Fatal("unacted player should be able to raise at least the last full increment")
	}
	s = next(t, s, Action{Kind: CheckCall})
	if s.Actor != 0 || s.ToCall() != 50 || s.IsLegal(Action{Kind: Raise, To: 230}) {
		t.Fatal("short all-in incorrectly reopens")
	}
}

func TestHeadsUpOrderAndForcedShortBlind(t *testing.T) {
	r := rules(t)
	s := NewHeadsUp(r, 3, 700, 0)
	if s.SB != s.Button || s.Actor != s.SB {
		t.Fatal("bad HU preflop order")
	}
	s = next(t, s, Action{Kind: CheckCall})
	s = next(t, s, Action{Kind: CheckCall})
	if s.Street != 1 || s.Actor != s.BB {
		t.Fatal("bad HU postflop order")
	}
	// Player 1's short blind is already covered by the SB; no call to
	// the nominal BB is possible and the first hand settles automatically.
	s = newAt(r, 3, [3]int{1496, 4, 0}, 0)
	if s.Hand == 1 {
		t.Fatal("invented a decision against a covered short blind")
	}
}

func TestObservationIsPublicAndSuitCanonical(t *testing.T) {
	s := New(rules(t), 77)
	o := s.Observation()
	s.holes[(s.Actor+1)%Seats], s.board = [2]Card{33, 34}, [5]Card{1, 2, 3, 4, 5}
	if !proto.Equal(o, s.Observation()) {
		t.Fatal("hidden state affects observation")
	}
	c := [2]Card{12, 26}
	b := []Card{3, 50, 16, 23, 8}
	for _, perm := range suitPermutations {
		p := func(c Card) Card { return Card(int(perm[c.Suit()])*13 + c.Rank()) }
		if canonicalCards(c, b) != canonicalCards([2]Card{p(c[1]), p(c[0])}, []Card{p(b[2]), p(b[0]), p(b[1]), p(b[3]), p(b[4])}) {
			t.Fatalf("equivalent inputs do not canonicalize under %v", perm)
		}
	}
	if canonicalCards(c, b) == canonicalCards(c, []Card{b[0], b[1], b[2], b[4], b[3]}) {
		t.Fatal("turn and river order was lost")
	}
}

func TestObservationCardIDsAgreeWithRankSuitEmbeddingIndices(t *testing.T) {
	// K and A of the same suit are tokens 12 and 13 after canonicalizing
	// to first suit. Two aces need two canonical suits; zero is padding.
	for _, test := range []struct {
		holes [2]Card
		want  [7]uint32
	}{
		{[2]Card{51, 50}, [7]uint32{12, 13}},
		{[2]Card{51, 25}, [7]uint32{13, 26}},
		{[2]Card{13, 26}, [7]uint32{1, 14}},
	} {
		if got := canonicalCards(test.holes, nil); got != test.want {
			t.Fatalf("wrong wire tokens for %v: %v != %v", test.holes, got, test.want)
		}
	}
}

func TestForkFutureDealsPreservesCurrentHand(t *testing.T) {
	s := New(rules(t), 990881)
	r := s.ForkFutureDeals(8191)
	if !proto.Equal(s.Observation(), r.Observation()) || s.holes != r.holes || s.board != r.board || r.seed != 8191 {
		t.Fatal("conditional probe changed the current hand")
	}
	if deck(s.seed, s.Hand+1) == deck(r.seed, r.Hand+1) {
		t.Fatal("future hands were not resampled")
	}
}

func TestFreshHandBoundaryHasNoCards(t *testing.T) {
	s := NewHeadsUp(rules(t), 202, 850, 1)
	a, ok := s.Boundary()
	if !ok || a.Legal != 0 || len(a.History) != 0 || len(a.Globals) != 32 {
		t.Fatalf("invalid opening boundary: %v", a)
	}
	for _, card := range a.Cards {
		if card != 0 {
			t.Fatal("private or future card leaked")
		}
	}
	s.holes = [3][2]Card{{1, 2}, {3, 4}, {5, 6}}
	s.board = [5]Card{7, 8, 9, 10, 11}
	b, _ := s.Boundary()
	if !proto.Equal(a, b) {
		t.Fatal("hidden state changes boundary features")
	}
	if _, ok := next(t, s, Action{Kind: CheckCall}).Boundary(); ok {
		t.Fatal("a mid-hand state was accepted as a Value boundary")
	}
}

func TestSeededTournaments(t *testing.T) {
	r := rules(t)
	var sawHU bool
	for seed := uint64(1); seed <= 1500; seed++ {
		play := func() []Action {
			s, random := New(r, seed), RNG(seed)
			var log []Action
			lastHand := 0
			for !s.Terminal() {
				if s.Hand != lastHand {
					checkDistinctDeal(t, s)
					lastHand = s.Hand
					sawHU = sawHU || s.Active() == 2
				}
				if len(log) > 5000 || s.Pot()+s.Players[0].Stack+s.Players[1].Stack+s.Players[2].Stack != 1500 {
					t.Fatalf("nontermination or invalid chip total: seed %d", seed)
				}
				grid, mask := s.Grid()
				seen := map[Action]bool{}
				pick := random.IntN(bits.OnesCount8(mask))
				var a Action
				for i, action := range grid {
					if mask&(1<<i) == 0 {
						continue
					}
					if seen[action] || !s.IsLegal(action) {
						t.Fatalf("duplicate or illegal grid action: %v", action)
					}
					seen[action] = true
					if pick == 0 {
						a = action
					}
					pick--
				}
				before := s
				s = next(t, s, a)
				if !s.Terminal() && s.Hand != before.Hand && s.Active() == 2 &&
					s.Hand == before.Hand+1 && s.Players[before.BB].Finish == 0 && s.BB == before.BB {
					t.Fatal("consecutive HU big blinds")
				}
				log = append(log, a)
			}
			var finish [4]int
			for _, p := range s.Players {
				finish[p.Finish]++
			}
			if finish != [4]int{0, 1, 1, 1} || s.Players[s.Winner()].Stack != 1500 {
				t.Fatal("incorrect finish")
			}
			return log
		}
		if log := play(); !reflect.DeepEqual(log, play()) {
			t.Fatalf("nondeterministic seed %d", seed)
		}
	}
	if !sawHU {
		t.Fatal("deck test did not reach heads-up")
	}
}

func checkDistinctDeal(t *testing.T, s State) {
	t.Helper()
	var seen uint64
	add := func(c Card) {
		bit := uint64(1) << c
		if c >= 52 || seen&bit != 0 {
			t.Fatalf("invalid/repeated card %d, seed %d hand %d", c, s.seed, s.Hand)
		}
		seen |= bit
	}
	for _, hole := range s.holes {
		add(hole[0])
		add(hole[1])
	}
	for _, c := range s.board {
		add(c)
	}
}

func TestFreshDecksArePermutationsAndMayRepeatCardsAcrossHands(t *testing.T) {
	var repeats int
	for seed := uint64(1); seed <= 256; seed++ {
		prev := deck(seed, 1)
		for h := 1; h <= 64; h++ {
			d := deck(seed, h)
			var seen uint64
			for _, c := range d {
				seen |= uint64(1) << c
			}
			if seen != 1<<52-1 {
				t.Fatalf("deck seed %d hand %d is not a permutation", seed, h)
			}
			if h > 1 && d[0] == prev[0] {
				repeats++
			}
			prev = d
		}
	}
	if repeats == 0 {
		t.Fatal("a card must be allowed to appear again in a different hand")
	}
}

func TestCounterfactualBranchOrderCannotChangeDeals(t *testing.T) {
	for seed := uint64(1); seed <= 64; seed++ {
		root := New(rules(t), seed)
		hole, board := root.holes, root.board
		resume := func(first Kind) State {
			s := next(t, root, Action{Kind: first})
			for !s.Terminal() && s.Hand == root.Hand {
				if s.holes != hole || s.board != board {
					t.Fatal("a current-hand action redrew cards")
				}
				s = next(t, s, Action{Kind: CheckCall})
			}
			if s.Terminal() || s.Hand != 2 {
				t.Fatal("expected a second hand in both branches")
			}
			checkDistinctDeal(t, s)
			return s
		}
		fold, call := resume(Fold), resume(CheckCall)
		againCall, againFold := resume(CheckCall), resume(Fold)
		if !reflect.DeepEqual(fold, againFold) || !reflect.DeepEqual(call, againCall) ||
			fold.holes != call.holes || fold.board != call.board || root.holes != hole || root.board != board {
			t.Fatal("sibling actions perturbed the seeded deck or modified an ancestor")
		}
	}
}

func TestNextInHandStopsBeforeTheNextDealAndBlinds(t *testing.T) {
	r := rules(t)
	for seed := uint64(1); seed <= 32; seed++ {
		s := New(r, seed)
		for {
			a := Action{Kind: CheckCall}
			settled, err := s.NextInHand(a)
			if err != nil {
				t.Fatal(err)
			}
			normal := next(t, s, a)
			if !settled.Terminal() {
				if !reflect.DeepEqual(normal, settled) {
					t.Fatal("hand-only step changed betting or turn order")
				}
				s = settled
				continue
			}
			if settled.Hand != s.Hand || settled.holes != s.holes || settled.board != s.board ||
				settled.Pot() != 0 || normal.Hand != s.Hand+1 {
				t.Fatal("hand terminal dealt new cards, retained chips in the pot, or did not stop")
			}
			var chips int
			for i, p := range settled.Players {
				chips += p.Stack
				if p.Stack != normal.Players[i].Stack+normal.Players[i].Paid {
					t.Fatal("hand payoff included the next blind")
				}
			}
			if chips != Seats*r.StartingStack {
				t.Fatal("hand settlement did not conserve chips")
			}
			resumed, err := settled.ResumeAfterHand()
			if err != nil || !reflect.DeepEqual(normal, resumed) {
				t.Fatalf("continuation bridge disagrees with tournament Next: %v", err)
			}
			break
		}
	}
}

func TestRanks(t *testing.T) {
	scores := [][7]Card{
		{0, 14, 28, 42, 5, 47, 11},  // high
		{0, 13, 28, 42, 5, 47, 11},  // pair
		{0, 13, 2, 41, 5, 47, 11},   // two pair
		{0, 13, 26, 42, 5, 47, 11},  // trips
		{12, 13, 27, 41, 3, 47, 11}, // wheel
		{0, 2, 5, 7, 11, 14, 42},    // flush
		{0, 13, 26, 1, 14, 27, 11},  // double trips
		{0, 13, 26, 39, 5, 47, 11},  // quads
		{0, 1, 2, 3, 12, 47, 11},    // wheel straight flush
	}
	for i, c := range scores {
		if category := Rank7(c) >> 20; category != uint32(i) {
			t.Errorf("case %d classified as %d", i, category)
		}
	}
}
