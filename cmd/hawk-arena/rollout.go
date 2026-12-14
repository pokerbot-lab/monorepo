package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"sync"

	"github.com/pokerbot-lab/poker-core/game"
	"github.com/pokerbot-lab/poker-core/policy"
	"github.com/pokerbot-lab/poker-core/search"
	"github.com/pokerbot-lab/poker-core/value"
)

// Evaluate the full inference ROLLOUT policy. Queue contention in an offline
// arena must not silently turn a challenger into its blueprint.
type arenaRollout struct {
	base   policy.Agent
	cfg    search.Config
	slots  chan struct{}
	mu     sync.Mutex
	counts map[string]int
}

func newArenaRollout(path string, rules game.Rules, c *brokerClient) (*arenaRollout, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var meta struct{ Total int }
	if err = json.Unmarshal(data, &meta); err != nil {
		return nil, err
	}
	if meta.Total != rules.TotalChips() {
		return nil, fmt.Errorf("incompatible WTA chip total %d", meta.Total)
	}
	net, err := value.LoadNet(path)
	if err != nil {
		return nil, err
	}
	return rolloutPolicy(c.act, c, net), nil
}

func rolloutPolicy(base policy.Agent, batch policy.BatchAgent, net search.BoundaryValue) *arenaRollout {
	return &arenaRollout{base: base, slots: make(chan struct{}, 32), counts: map[string]int{},
		cfg: search.Config{Worlds: 32, Workers: 32, MaxLikelihood: 16000, MaxDecisions: 128, Blend: .5,
			OpponentBatch: batch, Boundary: net, Tournament: true, Runouts: 24}}
}

func (r *arenaRollout) agent(seed uint64) policy.Agent {
	cfg := r.cfg
	cfg.Seed = seed
	return func(ctx context.Context, s game.State, _ []byte) (policy.Distribution, error) {
		select {
		case r.slots <- struct{}{}:
			defer func() { <-r.slots }()
		case <-ctx.Done():
			return policy.Distribution{}, ctx.Err()
		}
		v, err := s.SearchPublic()
		if err != nil {
			return policy.Distribution{}, err
		}
		base, err := r.base(ctx, v.Decision(), nil)
		if err != nil {
			return base, err
		}
		result, err := search.Evaluate(ctx, v, base, r.base, cfg)
		if err != nil {
			return base, err
		}
		r.mu.Lock()
		defer r.mu.Unlock()
		r.counts["roots"]++
		r.counts["likelihood_rows"] += result.LikelihoodRows
		r.counts["continuation_rows"] += result.DecisionRows
		if result.Fallback != "" {
			r.counts["fallback_"+result.Fallback]++
		} else {
			r.counts["completed"]++
		}
		if result.Changed {
			r.counts["changed"]++
		}
		return result.Policy, nil
	}
}

func (r *arenaRollout) stats() map[string]int {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := map[string]int{"worlds": r.cfg.Worlds, "runouts": r.cfg.Runouts}
	for k, v := range r.counts {
		out[k] = v
	}
	return out
}
