package main

import (
	"context"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
)

func TestRangeTraversalFromPostflop(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	table := cfr.Table{cfr.Random, cfr.Random, cfr.Random}
	for seed := uint64(1); seed < 200; seed++ {
		start := poker.New(rules, seed)
		seat := start.Actor
		for target := 2; target <= 8; target++ {
			prefix, reached, err := cfr.RegretHandStart(context.Background(), start, seed, seat, target, table, &cfr.Counters{})
			if err != nil || !reached {
				continue
			}
			post, ok, err := reachPostflop(context.Background(), prefix, seat, table, poker.RNG(seed), &cfr.Counters{})
			if err != nil || !ok {
				continue
			}
			view, err := post.SearchPublic()
			if err != nil {
				t.Fatal(err)
			}
			rivals := sampleRivals(view, poker.RNG(seed+1))
			world, err := view.World(rivals, seed+2)
			if err != nil {
				t.Fatal(err)
			}
			rows := 0
			est, err := cfr.HandRegretRootAt(context.Background(), rules, world, seed, seat, 1, target, table,
				serialFork, &cfr.Counters{}, nil, 0, 1, func(cfr.Example) error { rows++; return nil })
			if err != nil {
				t.Fatalf("seed=%d target=%d: %v", seed, target, err)
			}
			if !est.Reached || rows == 0 {
				t.Fatalf("seed=%d target=%d: reached=%v rows=%d", seed, target, est.Reached, rows)
			}
			return
		}
	}
	t.Fatal("no postflop decision found")
}
