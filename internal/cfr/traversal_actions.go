package cfr

import poker "github.com/pokerbot-lab/poker-core/game"

// ActionHistogram counts transitions by active-player count (HU, 3-Max),
// street and action (fold, check, call, three raises, all-in).
type ActionHistogram [2][4][poker.ActionCount + 1]uint64

type TraversalActions struct {
	PrefixHero, PrefixOpponents, TreeOpponents ActionHistogram
}

func ActionBucket(slot, toCall int) int {
	switch {
	case slot == 0:
		return 0
	case slot == 1 && toCall == 0:
		return 1
	default:
		return slot + 1 // 1 (call) -> 2; raise indices shift by one.
	}
}

func (h *ActionHistogram) Add(players, street, toCall, slot int) {
	h[players-2][street][ActionBucket(slot, toCall)]++
}

func (h *ActionHistogram) Merge(other *ActionHistogram) {
	for i, mode := range other {
		for j, street := range mode {
			for k, n := range street {
				h[i][j][k] += n
			}
		}
	}
}

const ActionHistogramSize = 2 * 4 * (poker.ActionCount + 1)

func (h *ActionHistogram) Flatten() []uint64 {
	out := make([]uint64, 0, ActionHistogramSize)
	for _, mode := range h {
		for _, street := range mode {
			out = append(out, street[:]...)
		}
	}
	return out
}
