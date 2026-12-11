package river

import (
	"context"
	"math/bits"

	"pokerlab/internal/cfr"
	"pokerlab/internal/poker"
)

type ply struct {
	sigma, actionValues, reach []float64
	child                      [2][]float64
}

type solver struct {
	tree        []poker.RiverNode
	hands       []hand
	regrets     [][]float64
	scratch     []ply
	rootAverage []float64
	rootValues  []float64
}

// solve resolves one public tree for every possible private hand, without
// taking the actual hero hand as an argument. This is ordinary public
// subgame CFR+; it is not a safe re-solving gadget.
func solve(ctx context.Context, tree []poker.RiverNode, hands []hand, reach [2][]float64, iterations int) ([]cfr.Distribution, error) {
	rows, _, err := solveWithValues(ctx, tree, hands, reach, iterations)
	return rows, err
}

// solveWithValues additionally returns the average counterfactual value of
// every legal root action for every hand, indexed as action*n+hand. The values
// are what a search-target pipeline needs: the policy says what to play, the
// values say what each action is worth.
func solveWithValues(ctx context.Context, tree []poker.RiverNode, hands []hand, reach [2][]float64, iterations int) ([]cfr.Distribution, []float64, error) {
	n := len(hands)
	s := solver{tree: tree, hands: hands, regrets: make([][]float64, len(tree)), scratch: make([]ply, len(tree)),
		rootAverage: make([]float64, poker.ActionCount*n), rootValues: make([]float64, poker.ActionCount*n)}
	for i, node := range tree {
		if node.Player >= 0 {
			s.regrets[i] = make([]float64, poker.ActionCount*n)
		}
	}
	out := [2][]float64{make([]float64, n), make([]float64, n)}
	for it := 1; it <= iterations; it++ {
		if err := ctx.Err(); err != nil {
			return nil, nil, err
		}
		s.walk(0, 0, reach, out, float64(it))
	}
	rows := make([]cfr.Distribution, n)
	m := float64(iterations) * float64(iterations+1) / 2
	for i := range rows {
		for a := range rows[i] {
			rows[i][a] = s.rootAverage[a*n+i] / m
		}
	}
	for i := range s.rootValues {
		s.rootValues[i] /= m
	}
	return rows, s.rootValues, nil
}

func (s *solver) walk(id, depth int, reach, out [2][]float64, weight float64) {
	node := s.tree[id]
	if node.Player < 0 {
		terminalValues(s.hands, reach[1], out[0], node.Payoffs[0])
		terminalValues(s.hands, reach[0], out[1], node.Payoffs[1])
		return
	}
	n, p := len(s.hands), node.Player
	reg := s.regrets[id]
	x := &s.scratch[depth]
	if x.sigma == nil {
		x.sigma, x.actionValues = make([]float64, poker.ActionCount*n), make([]float64, poker.ActionCount*n)
		x.reach = make([]float64, n)
		x.child = [2][]float64{make([]float64, n), make([]float64, n)}
	}

	var slots [poker.ActionCount]int
	var k int
	for mask := node.Legal; mask != 0; {
		a := bits.TrailingZeros8(mask)
		mask &^= 1 << a
		slots[k], k = a, k+1
	}
	for h := range s.hands {
		var total float64
		for _, a := range slots[:k] {
			total += reg[a*n+h]
		}
		for _, a := range slots[:k] {
			idx := a*n + h
			prob := 1 / float64(k)
			if total > 0 {
				prob = reg[idx] / total
			}
			x.sigma[idx] = prob
			if id == 0 {
				s.rootAverage[idx] += weight * prob
			}
		}
	}
	clear(out[0])
	clear(out[1])
	for _, a := range slots[:k] {
		off := a * n
		sigma := x.sigma[off : off+n]
		for h, w := range reach[p] {
			x.reach[h] = w * sigma[h]
		}
		nextReach := reach
		nextReach[p] = x.reach
		s.walk(node.Child[a], depth+1, nextReach, x.child, weight)
		copy(x.actionValues[off:off+n], x.child[p])
		for h := range s.hands {
			out[p][h] += sigma[h] * x.child[p][h]
			// Our reach already included sigma in the child's value for
			// the other player; applying it again would bias their regret.
			out[1-p][h] += x.child[1-p][h]
		}
	}
	if id == 0 {
		for _, a := range slots[:k] {
			off := a * n
			for h := range s.hands {
				s.rootValues[off+h] += weight * x.actionValues[off+h]
			}
		}
	}
	for _, a := range slots[:k] {
		for h, baseline := range out[p] {
			idx := a*n + h
			reg[idx] = max(0, reg[idx]+x.actionValues[idx]-baseline)
		}
	}
}
