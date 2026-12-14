package lab

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"
	"google.golang.org/protobuf/types/known/anypb"
	"google.golang.org/protobuf/types/known/wrapperspb"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/wire"
)

const PrefixBankRoots = 16384
const PrefixBankCompactTrees = 12288
const PrefixBankMaxExtra = 8192
const prefixBankProtocol = "chip-ev-prefix-bank-v1"
const prefixBankThreeMaxProtocol = "chip-ev-prefix-bank-3max-v1"
const prefixBankPrunedProtocol = "chip-ev-prefix-bank-pruned-v1"
const extraThreeMaxFirst, extraThreeMaxLast = 16, 20

func (o Options) prefixBankProtocol() string {
	if o.PrefixPruneDense {
		return prefixBankPrunedProtocol
	}
	if o.PrefixThreeMaxQuotas {
		return prefixBankThreeMaxProtocol
	}
	return prefixBankProtocol
}

func (o Options) prefixSourceCount() int {
	if o.PrefixPruneDense {
		return PrefixBankRoots
	}
	return o.Roots
}

func (o Options) threeMaxTreeTarget(hand, quota int) int {
	if !o.PrefixThreeMaxQuotas {
		return 0
	}
	var percent int
	switch {
	case hand >= 7 && hand <= 10:
		percent = 20
	case hand >= 11 && hand <= 15:
		percent = 15
	case o.PrefixThreeMaxExtra > 0 && hand >= extraThreeMaxFirst && hand <= extraThreeMaxLast:
		percent = 10
	}
	return (percent*quota + 99) / 100
}

// Format counters are always [HU, 3-Max], classified at the hand start.
type PrefixBankBin struct {
	Hand              int    `json:"hand"`
	Quota             int    `json:"quota"`
	Candidates        [2]int `json:"candidates_hu_3max"`
	Selected          [2]int `json:"selected_hu_3max"`
	DecisionTrees     [2]int `json:"decision_trees_hu_3max"`
	Shortfall         int    `json:"shortfall"`
	ThreeMaxTarget    int    `json:"three_max_target,omitempty"`
	ThreeMaxShortfall int    `json:"three_max_shortfall,omitempty"`
	ExtraCandidates   int    `json:"extra_3max_candidates,omitempty"`
	ExtraSelected     int    `json:"extra_3max_selected,omitempty"`
	Pruned            [2]int `json:"pruned_hu_3max,omitzero"`
	PrunedEmpty       int    `json:"pruned_empty,omitempty"`
}

type PrefixBankLine struct {
	Bins            []PrefixBankBin `json:"bins"`
	PrefixHero      []uint64        `json:"prefix_hero_actions"`
	PrefixOpponents []uint64        `json:"prefix_opponent_actions"`
	ExtraPrefixes   int             `json:"extra_3max_prefixes,omitempty"`
}

type PrefixBankReport struct {
	Artifact           string           `json:"artifact,omitempty"`
	Horizon            int              `json:"horizon"`
	PrefixesPerLine    int              `json:"prefixes_per_line"`
	Concurrency        int              `json:"max_concurrent_prefixes"`
	PeakConcurrency    int              `json:"peak_concurrent_prefixes"`
	PrefixSeconds      float64          `json:"prefix_seconds"`
	SelectionSeconds   float64          `json:"selection_seconds"`
	PrefixInference    neural.Workload  `json:"prefix_inference"`
	SelectionInference neural.Workload  `json:"selection_inference"`
	Lines              []PrefixBankLine `json:"lines"`
	LateTreesPerMinute [2]float64       `json:"late_11_plus_trees_per_minute_hu_3max"`
}

type prefixBankSlot struct {
	Source int                `json:"source"` // Index of the independently drawn prefix, or -1.
	Start  poker.HandBoundary `json:"start"`
}

type prefixBankSeal struct {
	Report PrefixBankReport   `json:"report"`
	Slots  [][]prefixBankSlot `json:"slots"`
}

type prefixCandidate struct {
	prefixBankSlot
	rank uint64
}

type prefixPool [cfr.MatchedLastHand + 1][]prefixCandidate

func prefixBankKey(it int) string { return fmt.Sprintf("prefix-bank-%04d", it) }

func (r *run) collectPrefixBank(ctx context.Context, it int, plans []datasetPlan, rulesJSON []byte) (prefixBankSeal, error) {
	var bank prefixBankSeal
	key := prefixBankKey(it)
	var roster []string
	for _, m := range plans[0].matchedRoster {
		roster = append(roster, m.GetId())
	}
	var prefixes int
	if r.options.PrefixPruneDense {
		prefixes = r.options.prefixSourceCount()
	}
	data, err := json.Marshal(struct {
		Rules         json.RawMessage
		Seed          uint64
		Generation    int
		Roots         int
		Horizon       int
		Concurrency   int
		Roster        []string
		ThreeMaxExtra int `json:",omitempty"`
		Prefixes      int `json:",omitempty"`
	}{rulesJSON, r.options.Seed, it, r.options.Roots, cfr.MatchedLastHand, r.options.PrefixWorkers, roster, r.options.PrefixThreeMaxExtra, prefixes})
	if err != nil {
		return bank, err
	}
	plan := &anypb.Any{TypeUrl: r.options.prefixBankProtocol(), Value: data}
	ref, receipt, err := artifactTask(ctx, r, key, "traverse", ".json", plan,
		func() *wrapperspb.UInt64Value { return &wrapperspb.UInt64Value{} },
		func(t taskTarget) (*wrapperspb.UInt64Value, error) {
			x, err := r.buildPrefixBank(ctx, it, plans)
			if err != nil {
				return nil, err
			}
			return wrapperspb.UInt64(x.Report.prefixCount()), writeJSON(t.local, x)
		})
	if err != nil {
		return bank, err
	}
	var raw bytes.Buffer
	if r.objects != nil {
		if err := r.objects.StreamRegistered(ctx, ref, &raw); err != nil {
			return bank, err
		}
	} else {
		b, err := os.ReadFile(ref)
		if err != nil {
			return bank, err
		}
		raw = *bytes.NewBuffer(b)
	}
	if err := json.Unmarshal(raw.Bytes(), &bank); err != nil {
		return bank, err
	}
	if !validPrefixBankReport(&bank.Report, r.options, false) || receipt.GetValue() != bank.Report.prefixCount() ||
		len(bank.Slots) != len(plans) {
		return bank, fmt.Errorf("invalid sealed prefix bank")
	}
	for line, slots := range bank.Slots {
		if err := validateBankSlots(slots, bank.Report.Lines[line], r.rules, plans[line], r.options.Roots, r.options.prefixSourceCount()); err != nil {
			return bank, fmt.Errorf("prefix bank line %d: %w", line, err)
		}
	}
	bank.Report.Artifact = ref
	return bank, nil
}

func (r PrefixBankReport) prefixCount() uint64 {
	n := r.PrefixesPerLine * len(r.Lines)
	for _, line := range r.Lines {
		n += line.ExtraPrefixes
	}
	return uint64(n)
}

func (r *run) buildPrefixBank(ctx context.Context, it int, plans []datasetPlan) (prefixBankSeal, error) {
	o, lines := r.options, len(plans)
	prefixes := o.prefixSourceCount()
	total := prefixes * lines
	report := PrefixBankReport{Horizon: cfr.MatchedLastHand, PrefixesPerLine: prefixes,
		Concurrency: o.PrefixWorkers, Lines: make([]PrefixBankLine, lines)}
	bank := prefixBankSeal{Slots: make([][]prefixBankSlot, lines)}
	agents := map[string]cfr.Agent{"": cfr.Random}
	for _, m := range plans[0].matchedRoster {
		if m != nil {
			agents[m.Id] = cfr.Network(r.batcher, m)
		}
	}
	tableFor := func(root rootPlan) (table cfr.Table) {
		for i, m := range root.table {
			table[i] = agents[m.GetId()]
		}
		return table
	}
	starts := make([][]poker.HandBoundary, total)
	var prefix cfr.Counters
	var busy, peak atomic.Int64
	lineActions := make([]cfr.TraversalActions, lines)
	locks := make([]sync.Mutex, lines)
	r.monitor.Stage(it, "cohort-prefix-bank", "natural tournament prefixes", "roots", total, &prefix)
	t := time.Now()
	window := r.batcher.StartWindowWithTimeline(o.inferenceInterval())
	err := cfr.Parallel(ctx, total, o.PrefixWorkers, func(ctx context.Context, i int) error {
		n := busy.Add(1)
		defer busy.Add(-1)
		for old := peak.Load(); n > old && !peak.CompareAndSwap(old, n); old = peak.Load() {
		}
		line, source := i%lines, i/lines
		root := plans[line].root(source)
		var actions cfr.TraversalActions
		x, err := cfr.CollectHandBoundaries(ctx, r.rules, root.seed, root.seat, report.Horizon, tableFor(root), &prefix, &actions)
		if err != nil {
			return fmt.Errorf("prefix line %d root %d: %w", line, source, err)
		}
		starts[i] = x
		locks[line].Lock()
		lineActions[line].PrefixHero.Merge(&actions.PrefixHero)
		lineActions[line].PrefixOpponents.Merge(&actions.PrefixOpponents)
		locks[line].Unlock()
		prefix.Roots.Add(1)
		return nil
	})
	report.PrefixInference, report.PrefixSeconds = window.End(), time.Since(t).Seconds()
	report.PeakConcurrency = int(peak.Load())
	if err != nil {
		return bank, err
	}
	log.Printf("G%d prefix bank: %d prefixes in %.2fs, peak active %d; %.0f neural rows/s, median batch %d, peak batch %d",
		it, total, report.PrefixSeconds, report.PeakConcurrency, float64(report.PrefixInference.Queries)/report.PrefixSeconds,
		report.PrefixInference.MedianRowBatch, report.PrefixInference.PeakBatch)

	var pools = make([]prefixPool, lines)
	quotas := cfr.MatchedHandQuotas(prefixes)
	for line := range lines {
		report.Lines[line] = PrefixBankLine{Bins: make([]PrefixBankBin, report.Horizon),
			PrefixHero: lineActions[line].PrefixHero.Flatten(), PrefixOpponents: lineActions[line].PrefixOpponents.Flatten()}
		for source := range prefixes {
			root := plans[line].root(source)
			for _, b := range starts[source*lines+line] {
				if quotas[b.Hand] > 0 {
					pools[line][b.Hand] = append(pools[line][b.Hand], prefixCandidate{
						prefixBankSlot: prefixBankSlot{Source: source, Start: b},
						rank:           poker.Seed(root.seed, 1939, uint64(b.Hand)),
					})
				}
				report.Lines[line].Bins[b.Hand-1].Candidates[b.Active()-2]++
			}
		}
	}
	r.monitor.Stage(it, "cohort-prefix-selection", "fill hand quotas from frozen prefixes", "", 0, nil)
	t = time.Now()
	window = r.batcher.StartWindowWithTimeline(o.inferenceInterval())
	var target func(int, int) int
	if o.PrefixThreeMaxQuotas {
		target = o.threeMaxTreeTarget
	}
	var extra func([]prefixCounts) ([]prefixPool, error)
	if o.PrefixThreeMaxExtra > 0 {
		extra = func(deficit []prefixCounts) ([]prefixPool, error) {
			return r.extraThreeMaxPrefixes(ctx, it, plans, deficit, report.Lines, tableFor)
		}
	}
	err = selectPrefixBank(ctx, o.PrefixWorkers, pools, quotas, report.Lines, bank.Slots,
		func(ctx context.Context, line int, s prefixBankSlot) (bool, error) {
			root := plans[line].root(s.Source)
			return cfr.BankedHandHasDecision(ctx, r.rules, s.Start, root.seed, root.seat, tableFor(root))
		}, target, extra)
	report.SelectionInference, report.SelectionSeconds = window.End(), time.Since(t).Seconds()
	if err == nil && o.PrefixPruneDense {
		for i := range bank.Slots {
			bank.Slots[i], err = pruneDensePrefixSlots(bank.Slots[i], &report.Lines[i])
			if err != nil {
				return bank, fmt.Errorf("compact prefix bank line %d: %w", i, err)
			}
		}
		log.Printf("G%d prefix bank: retained %d regret slots per line after trimming dense starts (ordinary prefixes %d per line)", it, o.Roots, prefixes)
	}
	bank.Report = report
	return bank, err
}

type prefixCounts = [cfr.MatchedLastHand + 1]int

// Scan one bounded batch for each line still missing useful late starts.
// Its source indices are disjoint from ordinary prefixes, so it has fresh
// tournament seeds and independent frozen roster draws without any cloning.
func (r *run) extraThreeMaxPrefixes(ctx context.Context, it int, plans []datasetPlan, deficit []prefixCounts,
	lines []PrefixBankLine, tableFor func(rootPlan) cfr.Table,
) ([]prefixPool, error) {
	o := r.options
	var needed []int
	for l, d := range deficit {
		for h := extraThreeMaxLast; h >= extraThreeMaxFirst; h-- {
			if d[h] > 0 {
				needed = append(needed, l)
				lines[l].ExtraPrefixes = o.PrefixThreeMaxExtra
				break
			}
		}
	}
	pools := make([]prefixPool, len(lines))
	if len(needed) == 0 {
		return pools, nil
	}
	total := len(needed) * o.PrefixThreeMaxExtra
	starts := make([][]poker.HandBoundary, total)
	var counters cfr.Counters
	r.monitor.Stage(it, "cohort-prefix-extra", "independent late 3-Max prefixes", "roots", total, &counters)
	started := time.Now()
	err := cfr.Parallel(ctx, total, o.PrefixWorkers, func(ctx context.Context, i int) error {
		l, source := needed[i%len(needed)], o.prefixSourceCount()+i/len(needed)
		root := plans[l].root(source)
		horizon := extraThreeMaxLast
		for deficit[l][horizon] == 0 {
			horizon--
		}
		x, err := cfr.CollectThreeMaxBoundaries(ctx, r.rules, root.seed, root.seat, horizon, tableFor(root), &counters)
		if err != nil {
			return fmt.Errorf("extra 3-Max prefix line %d root %d: %w", l, source, err)
		}
		starts[i] = x
		counters.Roots.Add(1)
		return nil
	})
	if err != nil {
		return nil, err
	}
	for i, x := range starts {
		l, source := needed[i%len(needed)], o.prefixSourceCount()+i/len(needed)
		root := plans[l].root(source)
		for _, b := range x {
			if deficit[l][b.Hand] > 0 && b.Hand >= extraThreeMaxFirst {
				pools[l][b.Hand] = append(pools[l][b.Hand], prefixCandidate{
					prefixBankSlot: prefixBankSlot{Source: source, Start: b},
					rank:           poker.Seed(root.seed, 1939, uint64(b.Hand)),
				})
				lines[l].Bins[b.Hand-1].ExtraCandidates++
			}
		}
	}
	log.Printf("G%d prefix bank: scanned %d supplemental 3-Max prefixes in %.2fs", it, total, time.Since(started).Seconds())
	r.monitor.Stage(it, "cohort-prefix-selection", "finish hand quotas from frozen prefixes", "", 0, nil)
	return pools, nil
}

// Fill each quota from its ranked starts. Probe only up to the first hero
// decision, replenishing misses from the same bin. Results are reduced in
// rank order, never worker completion order; no (source, hand) is reused.
func selectPrefixBank(ctx context.Context, workers int, pools []prefixPool, quota prefixCounts,
	lines []PrefixBankLine, slots [][]prefixBankSlot, probe func(context.Context, int, prefixBankSlot) (bool, error),
	target func(int, int) int, extra func([]prefixCounts) ([]prefixPool, error),
) error {
	type job struct {
		line int
		slot prefixBankSlot
	}
	selected := make([][cfr.MatchedLastHand + 1][]prefixBankSlot, len(pools))
	reserved := make([]prefixPool, len(pools))
	rank := func(a, b prefixCandidate) int {
		if n := cmp.Compare(a.rank, b.rank); n != 0 {
			return n
		}
		return cmp.Compare(a.Source, b.Source)
	}
	for l := range pools {
		for h := 1; h <= cfr.MatchedLastHand; h++ {
			bin := &lines[l].Bins[h-1]
			bin.Hand, bin.Quota = h, quota[h]
			if target != nil {
				bin.ThreeMaxTarget = target(h, quota[h])
			}
			slices.SortFunc(pools[l][h], rank)
			if bin.ThreeMaxTarget > 0 {
				for _, c := range pools[l][h] {
					if c.Start.Active() == 3 {
						reserved[l][h] = append(reserved[l][h], c)
					}
				}
			}
		}
	}
	fill := func(input []prefixPool, cursors []prefixCounts, threeMax, supplemental bool) error {
		for {
			var jobs []job
			for l, pool := range input {
				for h := 1; h <= cfr.MatchedLastHand; h++ {
					b := &lines[l].Bins[h-1]
					remaining := quota[h] - len(selected[l][h])
					if threeMax {
						remaining = max(0, b.ThreeMaxTarget-b.Selected[1])
					}
					i := cursors[l][h]
					end := min(i+remaining, len(pool[h]))
					for _, c := range pool[h][i:end] {
						jobs = append(jobs, job{l, c.prefixBankSlot})
					}
					cursors[l][h] = end
				}
			}
			if len(jobs) == 0 {
				return nil
			}
			ok := make([]bool, len(jobs))
			if err := cfr.Parallel(ctx, len(jobs), workers, func(ctx context.Context, i int) error {
				j := jobs[i]
				var err error
				ok[i], err = probe(ctx, j.line, j.slot)
				return err
			}); err != nil {
				return err
			}
			for i, j := range jobs {
				if ok[i] {
					h := j.slot.Start.Hand
					b := &lines[j.line].Bins[h-1]
					selected[j.line][h] = append(selected[j.line][h], j.slot)
					b.Selected[j.slot.Start.Active()-2]++
					if supplemental {
						b.ExtraSelected++
					}
				}
			}
		}
	}
	if target != nil {
		used := make([]prefixCounts, len(pools))
		if err := fill(reserved, used, true, false); err != nil {
			return err
		}
		for l := range pools {
			for h, n := range used[l] {
				if n == 0 {
					continue
				}
				// This prefix of the ranked 3-Max subpool was already tried.
				pools[l][h] = slices.DeleteFunc(pools[l][h], func(c prefixCandidate) bool {
					if n > 0 && c.Start.Active() == 3 {
						n--
						return true
					}
					return false
				})
			}
		}
		if extra != nil {
			deficit := make([]prefixCounts, len(pools))
			for l := range pools {
				for h := extraThreeMaxFirst; h <= extraThreeMaxLast; h++ {
					b := lines[l].Bins[h-1]
					deficit[l][h] = max(0, b.ThreeMaxTarget-b.Selected[1])
				}
			}
			reserve, err := extra(deficit)
			if err != nil {
				return err
			}
			for l := range reserve {
				for h := range reserve[l] {
					slices.SortFunc(reserve[l][h], rank)
				}
			}
			if err := fill(reserve, make([]prefixCounts, len(pools)), true, true); err != nil {
				return err
			}
		}
	}
	if err := fill(pools, make([]prefixCounts, len(pools)), false, false); err != nil {
		return err
	}
	for l := range pools {
		for h := 1; h <= cfr.MatchedLastHand; h++ {
			b := &lines[l].Bins[h-1]
			b.ThreeMaxShortfall = max(0, b.ThreeMaxTarget-b.Selected[1])
			got := selected[l][h]
			slots[l] = append(slots[l], got...)
			for range quota[h] - len(got) {
				slots[l] = append(slots[l], prefixBankSlot{Source: -1, Start: poker.HandBoundary{Hand: h}})
			}
		}
	}
	return nil
}

type prefixDonor struct{ hand, players, slots int }

var densePrefixDonors = [...]prefixDonor{{1, 3, 1024}, {8, 2, 1536}, {9, 2, 1536}}

// Start with the same ranked, prechecked bank as the full recipe. Remove
// only the low-ranked tail of the donor format, never a protected start.
// If a donor is short, use surplus HU in the other donor bins before #1.
func pruneDensePrefixSlots(slots []prefixBankSlot, line *PrefixBankLine) ([]prefixBankSlot, error) {
	if len(line.Bins) != cfr.MatchedLastHand || len(slots) != PrefixBankRoots {
		return nil, fmt.Errorf("dense pruning needs a complete %d-slot base bank", PrefixBankRoots)
	}
	var offsets [cfr.MatchedLastHand + 2]int
	for i, b := range line.Bins {
		if b.Quota < 0 {
			return nil, fmt.Errorf("negative quota on hand %d", i+1)
		}
		offsets[i+2] = offsets[i+1] + b.Quota
	}
	if offsets[len(offsets)-1] != len(slots) {
		return nil, fmt.Errorf("base quotas do not cover the bank")
	}
	skip := make([]bool, len(slots))
	remove := func(d prefixDonor, want int) int {
		b := &line.Bins[d.hand-1]
		for i := offsets[d.hand+1] - 1; want > 0 && i >= offsets[d.hand]; i-- {
			s := slots[i]
			if skip[i] || s.Source >= 0 && s.Start.Active() != d.players {
				continue
			}
			skip[i], want = true, want-1
			b.Quota--
			if s.Source == -1 {
				b.PrunedEmpty++
			} else {
				k := d.players - 2
				b.Selected[k]--
				b.Pruned[k]++
			}
		}
		return want
	}
	var missing int
	for _, donor := range densePrefixDonors {
		missing += remove(donor, donor.slots)
	}
	for _, i := range []int{1, 2, 0} {
		missing = remove(densePrefixDonors[i], missing)
	}
	if missing != 0 {
		return nil, fmt.Errorf("cannot trim %d more slots without removing protected starts", missing)
	}
	kept := make([]prefixBankSlot, 0, PrefixBankCompactTrees)
	for i, s := range slots {
		if !skip[i] {
			kept = append(kept, s)
		}
	}
	if len(kept) != PrefixBankCompactTrees {
		return nil, fmt.Errorf("trimmed bank has %d slots, expected %d", len(kept), PrefixBankCompactTrees)
	}
	return kept, nil
}

func (b PrefixBankBin) validPruning(enabled bool, full int) bool {
	removed := b.Pruned[0] + b.Pruned[1] + b.PrunedEmpty
	if b.Pruned[0] < 0 || b.Pruned[1] < 0 || b.PrunedEmpty < 0 || b.Quota < 0 || b.Quota+removed != full {
		return false
	}
	if removed == 0 {
		return true
	}
	if enabled {
		for _, donor := range densePrefixDonors {
			if b.Hand == donor.hand {
				return b.Pruned[3-donor.players] == 0 // The other format in this bin is protected.
			}
		}
	}
	return false
}

func validateBankSlots(slots []prefixBankSlot, line PrefixBankLine, rules poker.Rules, plan datasetPlan, roots, prefixes int) error {
	if len(slots) != roots {
		return fmt.Errorf("regret quota slot count changed")
	}
	offset := 0
	for _, b := range line.Bins {
		seen := make(map[int]bool)
		var formats [2]int
		var extra int
		for _, s := range slots[offset : offset+b.Quota] {
			if s.Start.Hand != b.Hand || s.Source < -1 || s.Source >= prefixes+line.ExtraPrefixes ||
				s.Source == -1 && s.Start != (poker.HandBoundary{Hand: b.Hand}) ||
				s.Source >= 0 && (seen[s.Source] || !s.Start.Valid(rules, plan.root(s.Source).seat)) {
				return fmt.Errorf("invalid or reused source for hand %d", b.Hand)
			}
			if s.Source >= 0 {
				seen[s.Source] = true
				formats[s.Start.Active()-2]++
			}
			if s.Source >= prefixes {
				if s.Start.Active() != 3 || b.Hand < extraThreeMaxFirst || b.Hand > extraThreeMaxLast {
					return fmt.Errorf("invalid supplemental 3-Max start on hand %d", b.Hand)
				}
				extra++
			}
		}
		if formats != b.Selected || extra != b.ExtraSelected {
			return fmt.Errorf("selected formats differ on hand %d", b.Hand)
		}
		offset += b.Quota
	}
	return nil
}

func validPrefixBankReport(r *PrefixBankReport, o Options, committed bool) bool {
	prefixes := o.prefixSourceCount()
	if r == nil || r.Horizon != cfr.MatchedLastHand || r.PrefixesPerLine != prefixes ||
		r.Concurrency != o.PrefixWorkers || r.PeakConcurrency < 1 || r.PeakConcurrency > r.Concurrency ||
		r.PrefixSeconds <= 0 || r.SelectionSeconds <= 0 || len(r.Lines) != o.PopulationSize {
		return false
	}
	quota := cfr.MatchedHandQuotas(prefixes)
	for _, line := range r.Lines {
		if len(line.Bins) != r.Horizon || len(line.PrefixHero) != cfr.ActionHistogramSize ||
			len(line.PrefixOpponents) != cfr.ActionHistogramSize ||
			line.ExtraPrefixes != 0 && line.ExtraPrefixes != o.PrefixThreeMaxExtra {
			return false
		}
		var total int
		for i, b := range line.Bins {
			total += b.Quota
			useful := b.Selected[1]
			if committed {
				useful = b.DecisionTrees[1]
			}
			if b.Hand != i+1 || !b.validPruning(o.PrefixPruneDense, quota[i+1]) || b.Selected[0]+b.Selected[1] > b.Quota ||
				b.Candidates[0] < 0 || b.Candidates[1] < 0 || b.Candidates[0]+b.Candidates[1] > prefixes ||
				b.ThreeMaxTarget != o.threeMaxTreeTarget(b.Hand, quota[i+1]) ||
				b.ThreeMaxShortfall != max(0, b.ThreeMaxTarget-useful) ||
				b.ExtraCandidates < 0 || b.ExtraCandidates > line.ExtraPrefixes ||
				b.ExtraSelected < 0 || b.ExtraSelected > min(b.ExtraCandidates, b.ThreeMaxTarget, b.Selected[1]) ||
				b.ExtraCandidates != 0 && (b.Hand < extraThreeMaxFirst || b.Hand > extraThreeMaxLast || b.ThreeMaxTarget == 0) ||
				committed && b.Shortfall != b.Quota-b.DecisionTrees[0]-b.DecisionTrees[1] {
				return false
			}
			for k, n := range b.DecisionTrees {
				ordinary := b.Selected[k]
				if k == 1 {
					ordinary -= b.ExtraSelected
				}
				if n < 0 || n > b.Selected[k] || ordinary+b.Pruned[k] > b.Candidates[k] || !committed && n != 0 {
					return false
				}
			}
		}
		if total != o.Roots {
			return false
		}
	}
	return true
}

func (b prefixBankSlot) wire() *wire.TraverseHandStart {
	v := &wire.TraverseHandStart{Hand: uint32(b.Start.Hand), Button: uint32(b.Start.Button), Clock: uint32(b.Start.Clock)}
	if b.Source >= 0 {
		for _, n := range b.Start.Stacks {
			v.Stacks = append(v.Stacks, uint32(n))
		}
	}
	return v
}
