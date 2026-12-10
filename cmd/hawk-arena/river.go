package main

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"

	"google.golang.org/protobuf/proto"
	"pokerlab/internal/batchbroker"
	"pokerlab/internal/cfr"
	"pokerlab/internal/poker"
	"pokerlab/internal/river"
	"pokerlab/internal/vr"
)

// networkDistribution accepts both exported policies: Hawk models emit a
// masked softmax, while the league checkpoints emit raw logits. Negative legal
// values or a legal sum far from one mean logits.
func networkDistribution(values [poker.ActionCount]float32, legal uint8) cfr.Distribution {
	logits := false
	sum := 0.0
	for i, v := range values {
		if legal&(1<<i) != 0 {
			if v < 0 {
				logits = true
			}
			sum += float64(v)
		}
	}
	if !logits && math.Abs(sum-1) > 0.02 {
		logits = true
	}
	return cfr.FromNetwork(values, legal, logits)
}

// brokerAgent adapts the arena's batched policy server to the cfr.Agent
// interface the river resolver expects for its blueprint and likelihood
// queries.
func brokerAgent(b *batchbroker.Broker) cfr.Agent {
	return func(ctx context.Context, s poker.State, _ []byte) (cfr.Distribution, error) {
		o, err := proto.Marshal(s.Observation())
		if err != nil {
			return cfr.Distribution{}, err
		}
		res, err := b.Infer(ctx, batchbroker.Request{Observation: o})
		if err != nil {
			return cfr.Distribution{}, err
		}
		_, legal := s.Grid()
		return networkDistribution(res.Values, legal), nil
	}
}

// riverAgent resolves HU river decisions with CFR+ over public ranges rebuilt
// from the blueprint, and blends the result back into the blueprint action
// distribution. Solves are bounded by a shared token pool because every
// resolve issues len(hands)*len(actions) likelihood queries.
func riverAgent(resolver *river.Resolver, blueprint cfr.Agent, tokens chan struct{}) cfr.Agent {
	inner := resolver.Agent(blueprint, nil)
	return func(ctx context.Context, s poker.State, obs []byte) (cfr.Distribution, error) {
		if !s.IsHeadsUpRiver() {
			return blueprint(ctx, s, obs)
		}
		select {
		case tokens <- struct{}{}:
			defer func() { <-tokens }()
		case <-ctx.Done():
			return blueprint(ctx, s, obs)
		}
		d, err := inner(ctx, s, obs)
		if err != nil {
			return blueprint(ctx, s, obs)
		}
		return d, nil
	}
}

// chooseAgent samples an action from a cfr.Agent and renormalizes over the
// legal grid, mirroring choose() for the broker path.
func chooseAgent(ctx context.Context, s poker.State, a cfr.Agent, rng *rand.Rand) (int, error) {
	d, err := a(ctx, s, nil)
	if err != nil {
		return 0, err
	}
	_, legal := s.Grid()
	var total float64
	for i := range d {
		if legal&(1<<i) == 0 {
			d[i] = 0
			continue
		}
		total += d[i]
	}
	if total <= 0 {
		return 0, fmt.Errorf("empty policy")
	}
	for i := range d {
		d[i] /= total
	}
	return vr.Draw(vr.Distribution(d), legal, rng.Float64())
}
