package cfr

import (
	"pokerlab/internal/poker"
)

const MatchedChip = "chip"

// MatchedHandTarget is the proposed A/B/C schedule. It does not replace the
// legacy fixed-cohort schedule. The target follows only the root's RNG.
func MatchedHandTarget(deal uint64, hero int) int {
	return matchedHandTarget(poker.RNG(poker.Seed(deal, 22, uint64(hero))))
}

func matchedHandTarget(r interface{ IntN(int) int }) int {
	switch u := r.IntN(100); {
	case u < 40:
		return sampleHandWeights(r, 1, []int{13674, 6903, 4700, 3138, 2150, 1442}, 32007)
	case u < 48:
		return 7
	case u < 70:
		return 8
	case u < 90:
		return 9
	default:
		return sampleHandWeights(r, 10, []int{
			1841, 1593, 1430, 1205, 1066, 889, 829, 703, 625, 551,
			425, 411, 318, 286, 230, 214, 173, 171, 131, 109,
			89, 91, 67, 62, 39, 37, 25, 24, 18, 10,
			11, 15, 1, 2, 2, 2, 3, 2,
		}, 13700)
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
