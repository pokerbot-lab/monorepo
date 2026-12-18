package main

import (
	"context"

	poker "github.com/pokerbot-lab/poker-core/game"
	"pokerlab/internal/cfr"
)

const heroGreedy = .7

// The input is masked and normalized. Match inference's first-slot tie break.
func greedyMix(p cfr.Distribution, share float64) cfr.Distribution {
	best := 0
	for i := range p {
		if p[i] > p[best] {
			best = i
		}
	}
	for i := range p {
		p[i] *= 1 - share
	}
	p[best] += share
	return p
}

// The same table is used by prefix likelihoods and all WorldValue branches.
func greedyAgent(a cfr.Agent, share float64) cfr.Agent {
	return func(ctx context.Context, s poker.State, obs []byte) (cfr.Distribution, error) {
		p, err := a(ctx, s, obs)
		if err != nil {
			return p, err
		}
		return greedyMix(p, share), nil
	}
}

// Keep the unmodified teacher policy for loss, anchor and source parity checks.
func (d decisionCollector) behavior(ctx context.Context, s poker.State, hero int, table cfr.Table) (cfr.Distribution, cfr.Distribution, error) {
	if d.br6 && s.Actor == hero {
		p, err := d.pool.current.distribution(ctx, s)
		return p, greedyMix(p, heroGreedy), err
	}
	p, err := table[s.Actor](ctx, s, nil)
	return p, p, err
}
