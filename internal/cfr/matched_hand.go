package cfr

import (
	poker "github.com/pokerbot-lab/poker-core/game"
)

const MatchedChip = "chip"

var matchedEarlyHands = [...]int{13674, 6903, 4700, 3138, 2150, 1442}
var matchedLateHands = [...]int{
	1841, 1593, 1430, 1205, 1066, 889, 829, 703, 625, 551,
	425, 411, 318, 286, 230, 214, 173, 171, 131, 109,
	89, 91, 67, 62, 39, 37, 25, 24, 18, 10,
	11, 15, 1, 2, 2, 2, 3, 2,
}

const MatchedLastHand = 9 + len(matchedLateHands)

// MatchedHandQuotas apportions the existing target probabilities to a fixed
// number of tree slots. Remainders go to larger fractions, then lower hands.
func MatchedHandQuotas(slots int) [MatchedLastHand + 1]int {
	const early, late = 32007, 13700
	const denom = int64(100 * early * late)
	var weights, remainders [MatchedLastHand + 1]int64
	for i, w := range matchedEarlyHands {
		weights[i+1] = 40 * late * int64(w)
	}
	for i, w := range []int{8, 22, 20} {
		weights[i+7] = int64(w) * early * late
	}
	for i, w := range matchedLateHands {
		weights[i+10] = 10 * early * int64(w)
	}
	var out [MatchedLastHand + 1]int
	left := slots
	for i := 1; i <= MatchedLastHand; i++ {
		n := int64(slots) * weights[i]
		out[i], remainders[i] = int(n/denom), n%denom
		left -= out[i]
	}
	for range left {
		best := 1
		for i := 2; i <= MatchedLastHand; i++ {
			if remainders[i] > remainders[best] {
				best = i
			}
		}
		out[best]++
		remainders[best] = -1
	}
	return out
}

// MatchedHandTarget is the proposed A/B/C schedule. It does not replace the
// legacy fixed-cohort schedule. The target follows only the root's RNG.
func MatchedHandTarget(deal uint64, hero int) int {
	return matchedHandTarget(poker.RNG(poker.Seed(deal, 22, uint64(hero))))
}

func matchedHandTarget(r interface{ IntN(int) int }) int {
	switch u := r.IntN(100); {
	case u < 40:
		return sampleHandWeights(r, 1, matchedEarlyHands[:], 32007)
	case u < 48:
		return 7
	case u < 70:
		return 8
	case u < 90:
		return 9
	default:
		return sampleHandWeights(r, 10, matchedLateHands[:], 13700)
	}
}

func sampleHandWeights(r interface{ IntN(int) int }, first int, weights []int, total int) int {
	ticket := r.IntN(total)
	for i, weight := range weights {
		if ticket < weight {
			return first + i
		}
		ticket -= weight
	}
	panic("matched hand weights do not cover their range")
}
