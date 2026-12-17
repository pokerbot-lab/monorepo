package main

import (
	"math"
	"os"
	"testing"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"
	wta "github.com/pokerbot-lab/poker-core/value"
	"pokerlab/internal/batchbroker"
	"pokerlab/internal/cfr"
	"pokerlab/internal/hawkpool"
)

// Opt-in integration probe: same river, same 32 hands, fresh CPU-side
// caches. The one-worker run reproduces the serial tail of a shard.
func TestRiverSchedulingWithPool(t *testing.T) {
	model := os.Getenv("HAWK_BENCH_POLICY")
	if model == "" {
		t.Skip("requires HAWK_BENCH_POLICY, HAWK_BENCH_WTA and HAWK_POOL_SOCKET")
	}
	pool, err := hawkpool.Dial(os.Getenv("HAWK_POOL_SOCKET"))
	if err != nil {
		t.Fatal(err)
	}
	defer pool.Close()
	net, err := wta.LoadNet(os.Getenv("HAWK_BENCH_WTA"))
	if err != nil {
		t.Fatal(err)
	}
	r, err := poker.LoadRules("../../config/spin3x4-live.json")
	if err != nil {
		t.Fatal(err)
	}
	r.Grid10 = true
	s := poker.NewHeadsUp(r, 79, 750, 0)
	for _, slot := range []int{9, 3} {
		grid, mask := s.Grid()
		if mask&(1<<slot) == 0 {
			t.Fatal(grid)
		}
		s, err = s.NextInHand(grid[slot])
		if err != nil {
			t.Fatal(err)
		}
	}
	for s.Street < 3 {
		s, err = s.NextInHand(poker.Action{Kind: poker.CheckCall})
		if err != nil || s.Terminal() {
			t.Fatal(err)
		}
	}
	var ref decisionRow
	for _, workers := range []int{1, 32} {
		o := pool.Oracle(model)
		b := batchbroker.New(o, batchbroker.Config{BatchSize: 2048, MaxInFlight: 2, FlushInterval: 2 * time.Millisecond, QueueSize: 2048})
		a := &agent{broker: b, oracle: o}
		p, err := a.distribution(t.Context(), s)
		if err != nil {
			t.Fatal(err)
		}
		f := a.cfrAgent()
		root := decision{s, 79, 123, p, cfr.Table{f, f, f}, [2]string{"self", ""}}
		d := decisionCollector{net: net, workers: workers, particles: 32, runouts: 24, depth: 6}
		rows := make([]decisionRow, 1)
		start := time.Now()
		err = d.priceBatch(t.Context(), []decision{root}, rows)
		b.Close()
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("workers=%d elapsed=%s ess=%.6f", workers, time.Since(start), rows[0].ESS)
		if workers == 1 {
			ref = rows[0]
			continue
		}
		for j, x := range rows[0].Q {
			if math.Abs(x-ref.Q[j]) > 1e-5 || math.Abs(rows[0].AdvVar[j]-ref.AdvVar[j]) > 1e-5 {
				t.Fatalf("slot %d changed: %+v vs %+v", j, rows[0], ref)
			}
		}
	}
}
