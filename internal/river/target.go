package river

import (
	"math"

	"pokerlab/internal/poker"
)

// TargetFromValues turns the solved root action values of one private hand into
// a training target: softmax(q/tau) over the legal slots. This is the piece a
// search-target pipeline writes instead of a sampled rollout advantage.
func TargetFromValues(values []float64, hand, n int, legal uint8, tau float64) [poker.ActionCount]float64 {
	var out [poker.ActionCount]float64
	if hand < 0 || hand >= n || tau <= 0 {
		return out
	}
	best := math.Inf(-1)
	any := false
	for a := 0; a < poker.ActionCount; a++ {
		if legal&(1<<a) == 0 {
			continue
		}
		q := values[a*n+hand]
		if q > best {
			best = q
		}
		any = true
	}
	if !any || math.IsInf(best, -1) || math.IsNaN(best) {
		return out
	}
	var total float64
	for a := 0; a < poker.ActionCount; a++ {
		if legal&(1<<a) == 0 {
			continue
		}
		w := math.Exp((values[a*n+hand] - best) / tau)
		if math.IsNaN(w) || w < 0 {
			w = 0
		}
		out[a] = w
		total += w
	}
	if total <= 0 {
		return out
	}
	for a := range out {
		out[a] /= total
	}
	return out
}
