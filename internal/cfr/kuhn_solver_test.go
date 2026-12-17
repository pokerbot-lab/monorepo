package cfr

import (
	"context"
	"math"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
)

// Kuhn has six information sets per player. Exhaustively enumerating
// deterministic responses gives an exact NashConv, independent of sampling.
func TestTabularKuhnExactBestResponse(t *testing.T) {
	type profile [2][6]Distribution
	var regret, avg profile
	ctx := context.Background()
	index := func(s kuhn, actor int) int {
		i := s.cards[actor] * 2
		if s.trace == "pb" || s.trace == "b" {
			i++
		}
		return i
	}
	const iterations = 2500
	for range iterations {
		var strategy, next profile
		for i := range strategy {
			for j := range strategy[i] {
				reg := regret[i][j]
				strategy[i][j] = FromNetwork([poker.ActionCount]float32{float32(reg[0]), float32(reg[1])}, 3, false)
			}
		}
		var walk func(kuhn, [2]float64) float64
		walk = func(s kuhn, reach [2]float64) float64 {
			node, _ := describeKuhn(ctx, s)
			if node.Leaf {
				return node.Value
			}
			i := node.Actor
			k := index(s, i)
			p := strategy[i][k]
			var v [2]float64
			for a := range v {
				avg[i][k][a] += reach[i] * p[a] / 6
				nextReach := reach
				nextReach[i] *= p[a]
				child, _ := node.Child(a)
				v[a] = walk(child, nextReach)
			}
			mean := p[0]*v[0] + p[1]*v[1]
			for a := range v {
				sign := 1 - 2*float64(i)
				next[i][k][a] += sign * reach[1-i] * (v[a] - mean) / 6
			}
			return mean
		}
		for _, deal := range kuhnDeals {
			walk(kuhn{cards: deal}, [2]float64{1, 1})
		}
		for i := range regret {
			for j := range regret[i] {
				for a := range 2 {
					regret[i][j][a] += next[i][j][a]
				}
			}
		}
	}
	for i := range avg {
		for j, sum := range avg[i] {
			n := sum[0] + sum[1]
			avg[i][j] = Distribution{sum[0] / n, sum[1] / n}
		}
	}
	value := func(p profile) float64 {
		var walk func(kuhn) float64
		walk = func(s kuhn) float64 {
			n, _ := describeKuhn(ctx, s)
			if n.Leaf {
				return n.Value
			}
			var out float64
			for a := range 2 {
				child, _ := n.Child(a)
				out += p[n.Actor][index(s, n.Actor)][a] * walk(child)
			}
			return out
		}
		var total float64
		for _, deal := range kuhnDeals {
			total += walk(kuhn{cards: deal}) / 6
		}
		return total
	}
	equilibrium := value(avg)
	if math.Abs(equilibrium+1.0/18) > 0.01 {
		t.Fatalf("Kuhn EV %.5f outside known value -1/18", equilibrium)
	}
	upper, lower := math.Inf(-1), math.Inf(1)
	for seat := range 2 {
		for mask := range 1 << 6 {
			p := avg
			for i := range 6 {
				a := float64(mask >> i & 1)
				p[seat][i] = Distribution{1 - a, a}
			}
			v := value(p)
			if seat == 0 {
				upper = max(upper, v)
			} else {
				lower = min(lower, v)
			}
		}
	}
	if conv := upper - lower; conv > 0.04 || conv < 0 {
		t.Fatalf("Kuhn NashConv %.5f, exact response values %.5f/%.5f", conv, upper, lower)
	}
}
