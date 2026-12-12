package main

import (
	"math"
	"math/rand/v2"

	"pokerlab/internal/poker"
)

// trueRivals returns the opponent cards of the deal that actually happened.
// The reference particle filter keeps it as particle zero, with its weight set
// by the likelihood of the observed actions.
func trueRivals(s poker.State, view poker.SearchView) [poker.Seats][2]poker.Card {
	var out [poker.Seats][2]poker.Card
	live := view.LiveSeats()
	for seat := 0; seat < poker.Seats; seat++ {
		if seat == view.Hero() || live&(1<<seat) == 0 {
			continue
		}
		out[seat] = s.Hole(seat)
	}
	return out
}

// selectStratified is systematic resampling: one draw per equal-probability
// stratum. It has lower variance than independent categorical draws and is the
// scheme the reference uses.
func selectStratified(logw []float64, n int, rng *rand.Rand) []int {
	if n > len(logw) {
		n = len(logw)
	}
	if n <= 0 || len(logw) == 0 {
		return nil
	}
	best := math.Inf(-1)
	for _, w := range logw {
		if w > best {
			best = w
		}
	}
	weights := make([]float64, len(logw))
	var total float64
	for i, lw := range logw {
		if math.IsInf(best, -1) {
			weights[i] = 1
		} else {
			weights[i] = math.Exp(lw - best)
		}
		total += weights[i]
	}
	if total <= 0 {
		for i := range weights {
			weights[i] = 1
		}
		total = float64(len(weights))
	}
	step := total / float64(n)
	u := rng.Float64() * step
	out := make([]int, 0, n)
	seen := make(map[int]bool, n)
	idx := 0
	cumulative := weights[0]
	for k := 0; k < n; k++ {
		target := u + float64(k)*step
		for target > cumulative && idx < len(weights)-1 {
			idx++
			cumulative += weights[idx]
		}
		if !seen[idx] {
			seen[idx] = true
			out = append(out, idx)
		}
	}
	return out
}
