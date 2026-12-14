package cfr

import (
	"context"
	"testing"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"
)

// Cost probe for the full hand tree target (option A) against the sampling
// traversal the collector uses today (~50 ms per hand with four rollouts).
func TestFullTreeHandCost(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	rules.ExactBlindClock = true
	table := Table{Heuristic("pushfold"), Heuristic("tight"), Heuristic("pressure")}
	const hands = 24
	var nodes, rows int64
	var seconds float64
	for i := 0; i < hands; i++ {
		boundary, _ := poker.FirstTournamentHand(rules, poker.Seed(5150, uint64(i)))
		counts := &Counters{}
		var actions ActionHistogram
		start := time.Now()
		_, err := BankedHandRegretRoot(context.Background(), rules, boundary, poker.Seed(9000, uint64(i)), 0, 1,
			table, nil, counts, &actions, func(Example) error {
				rows++
				return nil
			})
		seconds += time.Since(start).Seconds()
		nodes += int64(counts.Nodes.Load())
		if err != nil && err != ErrFullRegretDepth {
			t.Fatalf("hand %d: %v", i, err)
		}
	}
	t.Logf("full-tree: hands=%d nodes=%d rows=%d total=%.2fs per_hand=%.1fms",
		hands, nodes, rows, seconds, 1000*seconds/hands)
}
