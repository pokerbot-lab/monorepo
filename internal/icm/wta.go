// Package icm maps chip stacks to the probability of winning a winner-take-all
// tournament. Under Harville's equal-skill model the probability is the stack
// share; the deviation from that model is what a learned residual captures, and
// the rest of the pipeline treats this package as the analytic baseline.
package icm

// WTA returns each seat's probability of winning the tournament.
func WTA(stacks [3]int) [3]float64 {
	var total int
	for _, s := range stacks {
		if s > 0 {
			total += s
		}
	}
	var out [3]float64
	if total <= 0 {
		return out
	}
	for i, s := range stacks {
		if s > 0 {
			out[i] = float64(s) / float64(total)
		}
	}
	return out
}

// DeltaWTA is the change in the seat's win probability across a hand boundary.
// It is the quantity a training target should measure: chips are only a linear
// proxy for it when stacks are far from the payout boundary.
func DeltaWTA(before, after [3]int, seat int) float64 {
	if seat < 0 || seat >= 3 {
		return 0
	}
	return WTA(after)[seat] - WTA(before)[seat]
}
