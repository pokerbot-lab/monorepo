package lab

import (
	"context"
	"reflect"
	"sync/atomic"
	"testing"

	"pokerlab/internal/cfr"
	"pokerlab/internal/poker"
	"pokerlab/internal/traverse"
	"pokerlab/internal/wire"
)

func TestPrefixBankDefaultsAreOptIn(t *testing.T) {
	for _, on := range []bool{false, true} {
		o := Options{PrefixBank: on}
		o.ApplyChipEVDefaults(nil)
		shards, trees := o.bankedTreeSchedule(o.Iterations)
		if !on && (o.Roots != DirectAdvantageRoots || o.PrefixWorkers != 0 || trees != 0) ||
			on && (o.Roots != 16384 || o.PrefixWorkers != 8192 || o.ShardSize != 128 || shards != 128 || trees != 64 ||
				o.batcherConfig().QueueSize != traverse.MaxActiveRoots || o.batcherConfig().BatchSize != 2048) {
			t.Fatalf("unexpected prefix bank defaults: %+v", o)
		}
	}
}

func TestBankedTreeScheduleAppliesOnlyFromRequestedGeneration(t *testing.T) {
	o := Options{PrefixBank: true, TreeWorkers: 8192, TreeWorkersFrom: 17, Workers: 16, ShardSize: 128, Iterations: 19}
	if s, n := o.bankedTreeSchedule(16); s != 16 || n != 0 {
		t.Fatalf("altered old generation: %d shards × %d trees", s, n)
	}
	if s, n := o.bankedTreeSchedule(17); s != 128 || n != 64 {
		t.Fatalf("wrong new generation schedule: %d shards × %d trees", s, n)
	}
	for limit := 1; limit <= 8192; limit++ {
		o.TreeWorkers = limit
		s, n := o.bankedTreeSchedule(17)
		if s < 1 || n < 1 || s > 128 || n > 64 || s*n > limit {
			t.Fatalf("unsafe schedule at cap %d: %d shards × %d trees", limit, s, n)
		}
	}
}

func TestBankedTreeScheduleCannotMixExistingShardPlans(t *testing.T) {
	o := Options{PrefixBank: true, TreeWorkers: 8192, TreeWorkersFrom: 17, Workers: 16, ShardSize: 128, Iterations: 19}
	check := func(it int) {
		t.Helper()
		job := &wire.TraverseJob{Shard: "first-shard", Iteration: int32(it), BankedHandRegret: true}
		at := func(int) (*wire.TraverseJob, map[string]*wire.Model) { return job, nil }
		legacy, err := artifactPlanID(job)
		if err != nil {
			t.Fatal(err)
		}
		plan, err := o.regretExecutionPlan(job)
		if err != nil {
			t.Fatal(err)
		}
		current, err := artifactPlanID(plan)
		if err != nil || (current == legacy) != (it == 16) {
			t.Fatalf("legacy hashes changed or schedule not bound: legacy=%s, current=%s, err=%v", legacy, current, err)
		}
		saved := map[string]string{job.Shard: current}
		if err := o.verifyTreeSchedule(it, saved, 1, at); err != nil {
			t.Fatal(err)
		}
		next := o
		next.TreeWorkers = 4096
		if err := next.verifyTreeSchedule(it, saved, 1, at); (err != nil) != (it == 17) {
			t.Fatalf("unexpected override check for G%d: %v", it, err)
		}
	}
	check(16)
	check(17)
}

func TestPrefixBankFillsOneHandFromReserveAndReportsExhaustion(t *testing.T) {
	run := func(workers int) ([]prefixBankSlot, PrefixBankLine, int64) {
		var quotas [cfr.MatchedLastHand + 1]int
		quotas[14], quotas[15] = 2, 2
		pools := make([]prefixPool, 1)
		good := func(h, source int, rank uint64) prefixCandidate {
			b := poker.HandBoundary{Hand: h, Button: 1, Clock: 412, Stacks: [3]int{0, 1200, 300}}
			return prefixCandidate{prefixBankSlot{Source: source, Start: b}, rank}
		}
		pools[0][14] = []prefixCandidate{good(14, 0, 2), good(14, 3, 4), good(14, 1, 1), good(14, 2, 3)}
		pools[0][15] = []prefixCandidate{good(15, 1, 0), good(15, 2, 1)}
		slots := make([][]prefixBankSlot, 1)
		lines := []PrefixBankLine{{Bins: make([]PrefixBankBin, cfr.MatchedLastHand)}}
		var probes atomic.Int64
		err := selectPrefixBank(t.Context(), workers, pools, quotas, lines, slots,
			func(_ context.Context, _ int, p prefixBankSlot) (bool, error) {
				probes.Add(1)
				return p.Source != 1, nil
			})
		if err != nil {
			t.Fatal(err)
		}
		return slots[0], lines[0], probes.Load()
	}
	a, la, pa := run(1)
	b, lb, pb := run(16)
	if !reflect.DeepEqual(a, b) || !reflect.DeepEqual(la, lb) || pa != 5 || pa != pb || len(b) != 4 ||
		b[0].Source != 0 || b[1].Source != 2 || b[2].Source != 2 || b[3].Source != -1 ||
		b[1].Start.Hand != 14 || b[2].Start.Hand != 15 || b[3].Start.Hand != 15 ||
		lb.Bins[13].Selected != [2]int{2, 0} || lb.Bins[14].Selected != [2]int{1, 0} {
		t.Fatalf("wrong deterministic bank: %v / %v, %d probes", a, b, pa)
	}
}
