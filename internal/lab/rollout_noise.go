package lab

import (
	"math"

	poker "github.com/pokerbot-lab/poker-core/game"
)

type RolloutNoiseReport struct {
	Protocol string               `json:"protocol"`
	Overall  RolloutNoiseGroup    `json:"overall"`
	Groups   [4]RolloutNoiseGroup `json:"groups"`
}

type RolloutNoiseGroup struct {
	Name          string      `json:"group"`
	Roots         int         `json:"roots_with_decisions"`
	DrawsPerArm   int         `json:"rollouts_per_arm"`
	SharedNodes   uint64      `json:"shared_action_rng_nodes"`
	SeparateNodes uint64      `json:"separate_action_rng_nodes"`
	Shared        float64     `json:"mean_pair_difference_variance_shared"`
	Separate      float64     `json:"mean_pair_difference_variance_separate"`
	DeltaCI95     *[2]float64 `json:"shared_minus_separate_ci95,omitempty"`
	m2            float64
	delta         float64
}

type rolloutNoiseRow struct {
	shared, separate           float64
	sharedNodes, separateNodes uint64
	drawsPerArm                int
}

// Bits are tournament wins for legal siblings in one replication.
// Average the sample variance of X(a)-X(b) over all distinct legal pairs.
// The independent unit for the final interval is a root, not a sibling pair.
func meanSiblingVariance(draws []uint8, legal uint16) float64 {
	n := float64(len(draws))
	var sum float64
	var pairs int
	for a := range poker.ActionCount {
		for b := a + 1; b < poker.ActionCount; b++ {
			if legal&(1<<a|1<<b) != (1<<a | 1<<b) {
				continue
			}
			var delta, square float64
			for _, draw := range draws {
				d := int(draw>>a&1) - int(draw>>b&1)
				delta += float64(d)
				square += float64(d * d)
			}
			sum += max(0, (square-delta*delta/n)/(n-1))
			pairs++
		}
	}
	return sum / float64(pairs)
}

func (g *RolloutNoiseGroup) add(r rolloutNoiseRow) {
	g.Roots++
	g.DrawsPerArm += r.drawsPerArm
	g.SharedNodes += r.sharedNodes
	g.SeparateNodes += r.separateNodes
	g.Shared += r.shared
	g.Separate += r.separate
	d := r.shared - r.separate
	newMean := g.delta + (d-g.delta)/float64(g.Roots)
	g.m2 += (d - g.delta) * (d - newMean)
	g.delta = newMean
}

func (g *RolloutNoiseGroup) finish() {
	if g.Roots == 0 {
		return
	}
	n := float64(g.Roots)
	g.Shared, g.Separate = g.Shared/n, g.Separate/n
	if g.Roots >= 2 {
		d := 1.96 * math.Sqrt(max(0, g.m2)/(n*(n-1)))
		g.DeltaCI95 = &[2]float64{g.delta - d, g.delta + d}
	}
}

func summarizeRolloutNoise(rows []cohortProbeRow) *RolloutNoiseReport {
	p := &RolloutNoiseReport{Protocol: "same-deals-shared-vs-separate-action-rng-v1", Overall: RolloutNoiseGroup{Name: "all reached roots"}}
	for i, name := range cohortProbeGroups {
		p.Groups[i].Name = name
	}
	for _, r := range rows {
		p.Overall.add(r.noise)
		p.Groups[r.group].add(r.noise)
	}
	p.Overall.finish()
	for i := range p.Groups {
		p.Groups[i].finish()
	}
	return p
}
