package lab

import (
	"strings"

	"pokerlab/internal/wire"
)

// The sampler and dashboard use this same ordered v1 axis layout.
var fitCoverageAxes = [...]struct {
	name string
	bins int
}{
	{"format_street", 8},
	{"format_stack", 8},
	{"hand_band", 6},
	{"call_price", 4},
	{"pot_shape", 4},
	{"private_hand", 169},
	{"board_texture", 13},
}

func validAdvantageReplay(t *wire.Trained, threeMax, coverage bool, steps, batch, microbatches int32) bool {
	r := t.GetFitCoverage()
	if !coverage {
		return r == nil && validThreeMaxReplay(t, threeMax, steps, batch, microbatches)
	}
	if r == nil || threeMax || t.GetThreeMaxReplay() != nil || t.GetAdvantageMicrobatches() != microbatches ||
		steps < 1 || batch != DirectAdvantageBatch || microbatches != 2 {
		return false
	}
	total, pool := int64(steps)*int64(batch)*int64(microbatches), r.GetUniquePool()
	digest := r.GetSelectionSha256()
	if r.GetSampledRows() != total || pool < total || pool > t.GetExamples() ||
		r.GetPriorityRows() < 0 || r.GetPriorityRows() > total/4 ||
		!curveDigest(digest) || digest != strings.ToLower(digest) || len(r.GetAxes()) != len(fitCoverageAxes) {
		return false
	}
	for i, spec := range fitCoverageAxes {
		a := r.Axes[i]
		goals := a.GetGoal()
		if a.GetName() != spec.name || len(a.GetAvailable()) != spec.bins || len(a.GetSampled()) != spec.bins ||
			i < 2 && len(goals) != spec.bins || i >= 2 && len(goals) != 0 {
			return false
		}
		leftPool, leftSampled := pool, total
		for j, n := range a.Available {
			s := a.Sampled[j]
			if n < 0 || n > leftPool || s < 0 || s > min(n, leftSampled) ||
				i < 2 && (goals[j] < 0 || goals[j] > min(n, total) || n > 0 && goals[j] == 0) {
				return false
			}
			leftPool, leftSampled = leftPool-n, leftSampled-s
		}
		if leftPool != 0 || leftSampled != 0 {
			return false
		}
	}
	street, texture := r.Axes[0], r.Axes[6]
	prePool, preSampled := street.Available[0]+street.Available[4], street.Sampled[0]+street.Sampled[4]
	cardPool, cardSampled := r.GetPostflopCardPool(), r.GetPostflopCardSampled()
	return texture.Available[0] == prePool && texture.Sampled[0] == preSampled &&
		cardPool <= pool-prePool && cardSampled <= min(cardPool, total-preSampled) &&
		(cardPool > 0 && pool > prePool || cardPool == 0 && pool == prePool) &&
		(cardSampled > 0 && total > preSampled || cardSampled == 0 && total == preSampled)
}
