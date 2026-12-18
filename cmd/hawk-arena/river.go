package main

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"

	poker "github.com/pokerbot-lab/poker-core/game"
	river "github.com/pokerbot-lab/poker-core/solver"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/batchbroker"
	"pokerlab/internal/cfr"
	"pokerlab/internal/vr"
)

// brokerAgent adapts the arena's batched policy server to the cfr.Agent
// interface the river resolver expects for its blueprint and likelihood
// queries.
// networkDistribution accepts both exported policies: Hawk models emit a
// masked softmax, while league checkpoints emit raw logits.
func networkDistribution(values [poker.ActionCount]float32, legal uint16) cfr.Distribution {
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

type brokerClient struct {
	broker  *batchbroker.Broker
	server  inferenceServer
	preflop *brokerClient
}

func (c *brokerClient) act(ctx context.Context, s poker.State, _ []byte) (cfr.Distribution, error) {
	if c.preflop != nil && s.Street == 0 {
		return c.preflop.act(ctx, s, nil)
	}
	o, err := proto.Marshal(s.Observation())
	if err != nil {
		return cfr.Distribution{}, err
	}
	res, err := c.broker.Infer(ctx, batchbroker.Request{Observation: o})
	if err != nil {
		return cfr.Distribution{}, err
	}
	_, legal := s.Grid()
	return networkDistribution(res.Values, legal), nil
}

// InferBatch sends the whole range likelihood as one batch. Going through the
// broker request by request leaves the shared daemon answering single-row
// calls, which is exactly the transport cost the batch exists to remove.
func (c *brokerClient) InferBatch(ctx context.Context, states []poker.State) ([]cfr.Distribution, error) {
	reqs := make([]batchbroker.Request, len(states))
	for i, s := range states {
		o, err := proto.Marshal(s.Observation())
		if err != nil {
			return nil, err
		}
		reqs[i] = batchbroker.Request{Observation: o}
	}
	res, err := c.server.InferBatch(ctx, reqs)
	if err != nil {
		return nil, err
	}
	if len(res) != len(states) {
		return nil, fmt.Errorf("batch returned %d rows for %d states", len(res), len(states))
	}
	out := make([]cfr.Distribution, len(states))
	for i, r := range res {
		_, legal := states[i].Grid()
		out[i] = networkDistribution(r.Values, legal)
	}
	return out, nil
}

// riverAgent resolves HU river decisions with CFR+ over public ranges rebuilt
// from the blueprint, and blends the result back into the blueprint action
// distribution. Solves are bounded by a shared token pool because every
// resolve issues len(hands)*len(actions) likelihood queries.
func riverAgent(resolver *river.Resolver, client *brokerClient, tokens chan struct{}) cfr.Agent {
	inner := resolver.AgentBatch(client.act, client, nil)
	return func(ctx context.Context, s poker.State, obs []byte) (cfr.Distribution, error) {
		if !s.IsHeadsUpRiver() {
			return client.act(ctx, s, obs)
		}
		select {
		case tokens <- struct{}{}:
			defer func() { <-tokens }()
		case <-ctx.Done():
			return client.act(ctx, s, obs)
		}
		d, err := inner(ctx, s, obs)
		if err != nil {
			return client.act(ctx, s, obs)
		}
		return d, nil
	}
}

// chooseAgent samples an action from a cfr.Agent and renormalizes over the
// legal grid, mirroring choose() for the broker path.
func chooseAgent(ctx context.Context, s poker.State, a cfr.Agent, rng *rand.Rand, greedy bool) (int, float64, error) {
	d, err := a(ctx, s, nil)
	if err != nil {
		return 0, 0, err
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
		return 0, 0, fmt.Errorf("empty policy")
	}
	for i := range d {
		d[i] /= total
	}
	u := rng.Float64() // keep the same random stream for subsequent decisions
	if greedy {
		return greedySlot(d), 0, nil
	}
	slot, derr := vr.Draw(vr.Distribution(d), legal, u)
	if derr != nil {
		return 0, 0, derr
	}
	return slot, math.Log(d[slot]), nil
}

// Input is already masked and normalized. Break ties by lowest slot.
func greedySlot(d cfr.Distribution) int {
	best := 0
	for i, p := range d {
		if p > d[best] {
			best = i
		}
	}
	return best
}
