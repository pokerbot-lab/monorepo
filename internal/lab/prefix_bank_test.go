package lab

import (
	"context"
	"reflect"
	"sync"
	"sync/atomic"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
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

func TestCompactPrefixBankRetainsProtectedStartsAndFullPrefixDomain(t *testing.T) {
	o := Options{PrefixBank: true, PrefixPruneDense: true, PrefixThreeMaxQuotas: true, PopulationSize: 1}
	o.ApplyChipEVDefaults(map[string]bool{"population-size": true})
	if o.Roots != PrefixBankCompactTrees || o.prefixSourceCount() != PrefixBankRoots || o.prefixBankProtocol() == prefixBankThreeMaxProtocol {
		t.Fatalf("independent prefix and tree budgets are not pinned: %+v", o)
	}
	for _, shift := range []bool{false, true} {
		line := PrefixBankLine{Bins: make([]PrefixBankBin, cfr.MatchedLastHand),
			PrefixHero: make([]uint64, cfr.ActionHistogramSize), PrefixOpponents: make([]uint64, cfr.ActionHistogramSize)}
		var slots, protected []prefixBankSlot
		quota := cfr.MatchedHandQuotas(PrefixBankRoots)
		for hand := 1; hand <= cfr.MatchedLastHand; hand++ {
			b := &line.Bins[hand-1]
			b.Hand, b.Quota, b.ThreeMaxTarget = hand, quota[hand], o.threeMaxTreeTarget(hand, quota[hand])
			for i := range b.Quota {
				players := 3
				if hand == 8 && i < 2000 || hand == 9 && (i < 2000 && !shift || i < 1400 && shift) {
					players = 2
				}
				s := prefixBankSlot{Source: (len(slots) + 12000) % PrefixBankRoots,
					Start: poker.HandBoundary{Hand: hand, Stacks: [3]int{500, 500, 500}}}
				if players == 2 {
					s.Start.Stacks = [3]int{0, 750, 750}
				}
				if hand != 1 && (hand != 8 && hand != 9 || players == 3) {
					protected = append(protected, s)
				}
				b.Candidates[players-2]++
				b.Selected[players-2]++
				slots = append(slots, s)
			}
		}
		kept, err := pruneDensePrefixSlots(slots, &line)
		if err != nil {
			t.Fatal(err)
		}
		var remainingProtected []prefixBankSlot
		for _, s := range kept {
			if s.Start.Hand != 1 && (s.Start.Hand != 8 && s.Start.Hand != 9 || s.Start.Active() == 3) {
				remainingProtected = append(remainingProtected, s)
			}
		}
		if len(kept) != PrefixBankCompactTrees || !reflect.DeepEqual(protected, remainingProtected) ||
			line.Bins[0].Pruned != [2]int{0, 1024} {
			t.Fatal("pruning removed protected starts or changed their order")
		}
		if !shift && (line.Bins[7].Pruned[0] != 1536 || line.Bins[8].Pruned[0] != 1536) ||
			shift && (line.Bins[7].Pruned[0] != 1672 || line.Bins[8].Pruned[0] != 1400) {
			t.Fatalf("wrong HU cuts: #%d=%v, #%d=%v", 8, line.Bins[7].Pruned, 9, line.Bins[8].Pruned)
		}
		r := &PrefixBankReport{Horizon: cfr.MatchedLastHand, Concurrency: o.PrefixWorkers, PeakConcurrency: 1,
			PrefixSeconds: 1, SelectionSeconds: 1, PrefixesPerLine: PrefixBankRoots, Lines: []PrefixBankLine{line}}
		if !validPrefixBankReport(r, o, false) {
			t.Fatal("compact prefix report rejected")
		}
		r.Lines[0].Bins[7].Pruned[0]--
		r.Lines[0].Bins[7].Pruned[1]++
		if validPrefixBankReport(r, o, false) {
			t.Fatal("accepted deletion of protected 3-Max from hand 8")
		}
	}
}

func TestThreeMaxReserveUsesNaturalThenSupplementalStartsAndKeepsHandQuota(t *testing.T) {
	o := Options{PrefixThreeMaxQuotas: true, PrefixThreeMaxExtra: 3}
	var quotas prefixCounts
	quotas[8], quotas[16], quotas[17] = 5, 11, 1
	candidate := func(hand, source, players int) prefixCandidate {
		b := poker.HandBoundary{Hand: hand, Stacks: [3]int{0, 800, 700}}
		if players == 3 {
			b.Stacks = [3]int{400, 600, 500}
		}
		return prefixCandidate{prefixBankSlot{Source: source, Start: b}, uint64(source)}
	}
	run := func(workers int) ([]prefixBankSlot, PrefixBankLine) {
		t.Helper()
		pools := make([]prefixPool, 1)
		for i := range 15 {
			pools[0][8] = append(pools[0][8], candidate(8, i, 2))
			pools[0][16] = append(pools[0][16], candidate(16, i, 2))
		}
		pools[0][8] = append(pools[0][8], candidate(8, 16, 3), candidate(8, 15, 3))
		pools[0][16] = append(pools[0][16], candidate(16, 15, 3))
		pools[0][17] = append(pools[0][17], candidate(17, 15, 3))
		slots := make([][]prefixBankSlot, 1)
		lines := []PrefixBankLine{{Bins: make([]PrefixBankBin, cfr.MatchedLastHand)}}
		seen := make(map[[2]int]int)
		var mu sync.Mutex
		err := selectPrefixBank(t.Context(), workers, pools, quotas, lines, slots,
			func(_ context.Context, _ int, c prefixBankSlot) (bool, error) {
				mu.Lock()
				seen[[2]int{c.Start.Hand, c.Source}]++
				mu.Unlock()
				return !(c.Start.Hand == 8 && c.Source == 15 || c.Start.Hand == 16 && c.Source >= 20), nil
			}, o.threeMaxTreeTarget, func(deficit []prefixCounts) ([]prefixPool, error) {
				if deficit[0][16] != 1 || deficit[0][17] != 0 || deficit[0][8] != 0 {
					t.Fatalf("wrong supplemental request: %v", deficit)
				}
				extra := make([]prefixPool, 1)
				extra[0][16] = []prefixCandidate{candidate(16, 20, 3)}
				return extra, nil
			})
		if err != nil {
			t.Fatal(err)
		}
		for key, n := range seen {
			if n != 1 {
				t.Fatalf("candidate %v probed %d times", key, n)
			}
		}
		return slots[0], lines[0]
	}
	a, aLine := run(1)
	b, bLine := run(16)
	if !reflect.DeepEqual(a, b) || !reflect.DeepEqual(aLine, bLine) || len(a) != 17 ||
		a[0].Source != 16 || a[5].Source != 15 || a[16].Start.Hand != 17 ||
		aLine.Bins[7].Selected != [2]int{4, 1} || aLine.Bins[15].Selected != [2]int{10, 1} ||
		aLine.Bins[15].ThreeMaxShortfall != 1 {
		t.Fatalf("wrong bank allocation: %v; bins: %+v / %+v", a, aLine.Bins[7], aLine.Bins[15])
	}
}

func TestThreeMaxSupplementalStartFillsOnlyDeficit(t *testing.T) {
	var quotas prefixCounts
	quotas[16] = 3
	lines := []PrefixBankLine{{Bins: make([]PrefixBankBin, cfr.MatchedLastHand)}}
	slots := make([][]prefixBankSlot, 1)
	err := selectPrefixBank(t.Context(), 2, make([]prefixPool, 1), quotas, lines, slots,
		func(_ context.Context, _ int, _ prefixBankSlot) (bool, error) { return true, nil },
		Options{PrefixThreeMaxQuotas: true, PrefixThreeMaxExtra: 2}.threeMaxTreeTarget,
		func(deficit []prefixCounts) ([]prefixPool, error) {
			if deficit[0][16] != 1 {
				t.Fatalf("wrong deficit: %v", deficit)
			}
			p := make([]prefixPool, 1)
			start := poker.HandBoundary{Hand: 16, Stacks: [3]int{300, 500, 700}}
			p[0][16] = []prefixCandidate{{prefixBankSlot{3, start}, 2}, {prefixBankSlot{4, start}, 1}}
			return p, nil
		})
	b := lines[0].Bins[15]
	if err != nil || b.ThreeMaxShortfall != 0 || b.ExtraSelected != 1 ||
		len(slots[0]) != 3 || slots[0][0].Source != 4 || slots[0][1].Source != -1 || slots[0][2].Source != -1 {
		t.Fatalf("wrong supplemental result: %v / %v / %v", slots[0], b, err)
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
			}, nil, nil)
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
