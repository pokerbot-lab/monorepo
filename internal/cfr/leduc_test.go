package cfr

import (
	"context"
	"math"
	"math/bits"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
)

type leduc struct {
	holes                        [2]int
	board, street, actor, raises int
	acted                        int
	folded                       int
	paid, streetPaid             [2]int
}

func leducNode(_ context.Context, s leduc) (Node[leduc], error) {
	if s.folded >= 0 {
		if s.folded == 0 {
			return Node[leduc]{Leaf: true, Value: -float64(s.paid[0])}, nil
		}
		return Node[leduc]{Leaf: true, Value: float64(s.paid[1])}, nil
	}
	if s.street == 2 {
		strength := func(card int) int {
			rank := card / 2
			if rank == s.board/2 {
				rank += 3
			}
			return rank
		}
		switch a, b := strength(s.holes[0]), strength(s.holes[1]); {
		case a > b:
			return Node[leduc]{Leaf: true, Value: float64(s.paid[1])}, nil
		case a < b:
			return Node[leduc]{Leaf: true, Value: -float64(s.paid[0])}, nil
		default:
			return Node[leduc]{Leaf: true}, nil
		}
	}
	if s.holes[0] < 0 || s.holes[1] < 0 || (s.street == 1 && s.board < 0) {
		mask := uint16(63)
		for _, c := range s.holes {
			if c >= 0 {
				mask &^= 1 << c
			}
		}
		return Node[leduc]{Actor: -1, Legal: mask, Probability: Uniform(mask), Child: func(i int) (leduc, error) {
			next := s
			switch {
			case s.holes[0] < 0:
				next.holes[0] = i
			case s.holes[1] < 0:
				next.holes[1] = i
			default:
				next.board = i
			}
			return next, nil
		}}, nil
	}
	toCall := max(s.streetPaid[0], s.streetPaid[1]) - s.streetPaid[s.actor]
	mask := uint16(2)
	if toCall > 0 {
		mask |= 1
	}
	if s.raises < 2 {
		mask |= 4
	}
	// A fixed nonuniform strategy only using observable information.
	rank := s.holes[s.actor] / 2
	p := FromNetwork([poker.ActionCount]float32{float32(5 - rank), 3, float32(2 + rank)}, mask, false)
	return Node[leduc]{Actor: s.actor, Legal: mask, Probability: p, Child: func(i int) (leduc, error) {
		next := s
		next.acted++
		switch i {
		case 0:
			next.folded = s.actor
		case 1:
			next.paid[s.actor] += toCall
			next.streetPaid[s.actor] += toCall
			if next.acted >= 2 {
				next.street++
				next.actor, next.acted, next.raises, next.streetPaid = 0, 0, 0, [2]int{}
				return next, nil
			}
		case 2:
			add := toCall + (s.street+1)*2
			next.paid[s.actor] += add
			next.streetPaid[s.actor] += add
			next.raises++
		}
		next.actor = 1 - s.actor
		return next, nil
	}}, nil
}

func TestExternalSamplingTwoStreetLeduc(t *testing.T) {
	ctx := context.Background()
	start := leduc{holes: [2]int{-1, -1}, board: -1, folded: -1, paid: [2]int{1, 1}}
	var exact func(leduc) float64
	exact = func(s leduc) float64 {
		n, _ := leducNode(ctx, s)
		if n.Leaf {
			return n.Value
		}
		var v float64
		for i := range bits.Len16(n.Legal) {
			if n.Legal&(1<<i) != 0 {
				child, _ := n.Child(i)
				v += n.Probability[i] * exact(child)
			}
		}
		return v
	}
	want := exact(start)
	r := poker.RNG(9001)
	const samples = 80000
	var found [2]int
	var sum float64
	for range samples {
		v, err := External(ctx, start, 0, r, leducNode, func(s leduc, _ Targets) error {
			found[s.street]++
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
		sum += v
	}
	if got := sum / samples; math.Abs(got-want) > 0.035 || found[0] < samples || found[1] < samples/2 {
		t.Fatalf("exact %.4f, sampled %.4f; traverser decisions %v", want, got, found)
	}
}
