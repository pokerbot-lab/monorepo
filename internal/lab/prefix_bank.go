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

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/poker"
	"pokerlab/internal/wire"

	"google.golang.org/protobuf/types/known/anypb"
	"google.golang.org/protobuf/types/known/wrapperspb"
)

const PrefixBankRoots = 16384
const prefixBankProtocol = "chip-ev-prefix-bank-v1"

// Format counters are always [HU, 3-Max], classified at the hand start.
type PrefixBankBin struct {
	Hand          int    `json:"hand"`
	Quota         int    `json:"quota"`
	Candidates    [2]int `json:"candidates_hu_3max"`
	Selected      [2]int `json:"selected_hu_3max"`
	DecisionTrees [2]int `json:"decision_trees_hu_3max"`
	Shortfall     int    `json:"shortfall"`
}

type PrefixBankLine struct {
	Bins            []PrefixBankBin `json:"bins"`
	PrefixHero      []uint64        `json:"prefix_hero_actions"`
	PrefixOpponents []uint64        `json:"prefix_opponent_actions"`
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
	data, err := json.Marshal(struct {
		Rules       json.RawMessage
		Seed        uint64
		Generation  int
		Roots       int
		Horizon     int
		Concurrency int
		Roster      []string
	}{rulesJSON, r.options.Seed, it, r.options.Roots, cfr.MatchedLastHand, r.options.PrefixWorkers, roster})
	if err != nil {
		return bank, err
	}
	plan := &anypb.Any{TypeUrl: prefixBankProtocol, Value: data}
	ref, receipt, err := artifactTask(ctx, r, key, "traverse", ".json", plan,
		func() *wrapperspb.UInt64Value { return &wrapperspb.UInt64Value{} },
		func(t taskTarget) (*wrapperspb.UInt64Value, error) {
			x, err := r.buildPrefixBank(ctx, it, plans)
			if err != nil {
				return nil, err
			}
			return wrapperspb.UInt64(uint64(x.Report.PrefixesPerLine * len(plans))), writeJSON(t.local, x)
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
	if receipt.GetValue() != uint64(len(plans)*r.options.Roots) || !validPrefixBankReport(&bank.Report, r.options, false) ||
		len(bank.Slots) != len(plans) {
		return bank, fmt.Errorf("invalid sealed prefix bank")
	}
	for line, slots := range bank.Slots {
		if err := validateBankSlots(slots, bank.Report.Lines[line].Bins, r.rules, plans[line], r.options.Roots); err != nil {
			return bank, fmt.Errorf("prefix bank line %d: %w", line, err)
		}
	}
	bank.Report.Artifact = ref
	return bank, nil
}

func (r *run) buildPrefixBank(ctx context.Context, it int, plans []datasetPlan) (prefixBankSeal, error) {
	o, lines := r.options, len(plans)
	total := o.Roots * lines
	report := PrefixBankReport{Horizon: cfr.MatchedLastHand, PrefixesPerLine: o.Roots,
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
	quotas := cfr.MatchedHandQuotas(o.Roots)
	for line := range lines {
		report.Lines[line] = PrefixBankLine{Bins: make([]PrefixBankBin, report.Horizon),
			PrefixHero: lineActions[line].PrefixHero.Flatten(), PrefixOpponents: lineActions[line].PrefixOpponents.Flatten()}
		for source := range o.Roots {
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
	err = selectPrefixBank(ctx, o.PrefixWorkers, pools, quotas, report.Lines, bank.Slots,
		func(ctx context.Context, line int, s prefixBankSlot) (bool, error) {
			root := plans[line].root(s.Source)
			return cfr.BankedHandHasDecision(ctx, r.rules, s.Start, root.seed, root.seat, tableFor(root))
		})
	report.SelectionInference, report.SelectionSeconds = window.End(), time.Since(t).Seconds()
	bank.Report = report
	return bank, err
}

// Fill each quota from its ranked starts. Probe only up to the first hero
// decision, replenishing misses from the same bin. Results are reduced in
// rank order, never worker completion order; no (source, hand) is reused.
func selectPrefixBank(ctx context.Context, workers int, pools []prefixPool, quota [cfr.MatchedLastHand + 1]int,
	lines []PrefixBankLine, slots [][]prefixBankSlot, probe func(context.Context, int, prefixBankSlot) (bool, error),
) error {
	type job struct {
		line int
		slot prefixBankSlot
	}
	cursors := make([][cfr.MatchedLastHand + 1]int, len(pools))
	selected := make([][cfr.MatchedLastHand + 1][]prefixBankSlot, len(pools))
	for l, pool := range pools {
		for h := 1; h <= cfr.MatchedLastHand; h++ {
			lines[l].Bins[h-1].Hand, lines[l].Bins[h-1].Quota = h, quota[h]
			slices.SortFunc(pool[h], func(a, b prefixCandidate) int {
				if n := cmp.Compare(a.rank, b.rank); n != 0 {
					return n
				}
				return cmp.Compare(a.Source, b.Source)
			})
		}
	}
	for {
		var jobs []job
		for l, pool := range pools {
			for h := 1; h <= cfr.MatchedLastHand; h++ {
				i := cursors[l][h]
				end := min(i+quota[h]-len(selected[l][h]), len(pool[h]))
				for _, c := range pool[h][i:end] {
					jobs = append(jobs, job{l, c.prefixBankSlot})
				}
				cursors[l][h] = end
			}
		}
		if len(jobs) == 0 {
			break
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
				selected[j.line][h] = append(selected[j.line][h], j.slot)
				lines[j.line].Bins[h-1].Selected[j.slot.Start.Active()-2]++
			}
		}
	}
	for l := range pools {
		for h := 1; h <= cfr.MatchedLastHand; h++ {
			got := selected[l][h]
			slots[l] = append(slots[l], got...)
			for range quota[h] - len(got) {
				slots[l] = append(slots[l], prefixBankSlot{Source: -1, Start: poker.HandBoundary{Hand: h}})
			}
		}
	}
	return nil
}

func validateBankSlots(slots []prefixBankSlot, bins []PrefixBankBin, rules poker.Rules, plan datasetPlan, roots int) error {
	if len(slots) != roots {
		return fmt.Errorf("regret quota slot count changed")
	}
	offset := 0
	for _, b := range bins {
		seen := make(map[int]bool)
		var formats [2]int
		for _, s := range slots[offset : offset+b.Quota] {
			if s.Start.Hand != b.Hand || s.Source < -1 || s.Source >= roots ||
				s.Source == -1 && s.Start != (poker.HandBoundary{Hand: b.Hand}) ||
				s.Source >= 0 && (seen[s.Source] || !s.Start.Valid(rules, plan.root(s.Source).seat)) {
				return fmt.Errorf("invalid or reused source for hand %d", b.Hand)
			}
			if s.Source >= 0 {
				seen[s.Source] = true
				formats[s.Start.Active()-2]++
			}
		}
		if formats != b.Selected {
			return fmt.Errorf("selected formats differ on hand %d", b.Hand)
		}
		offset += b.Quota
	}
	return nil
}

func validPrefixBankReport(r *PrefixBankReport, o Options, committed bool) bool {
	if r == nil || r.Horizon != cfr.MatchedLastHand || r.PrefixesPerLine != o.Roots ||
		r.Concurrency != o.PrefixWorkers || r.PeakConcurrency < 1 || r.PeakConcurrency > r.Concurrency ||
		r.PrefixSeconds <= 0 || r.SelectionSeconds <= 0 || len(r.Lines) != o.PopulationSize {
		return false
	}
	quota := cfr.MatchedHandQuotas(o.Roots)
	for _, line := range r.Lines {
		if len(line.Bins) != r.Horizon || len(line.PrefixHero) != cfr.ActionHistogramSize ||
			len(line.PrefixOpponents) != cfr.ActionHistogramSize {
			return false
		}
		for i, b := range line.Bins {
			if b.Hand != i+1 || b.Quota != quota[b.Hand] || b.Selected[0]+b.Selected[1] > b.Quota ||
				b.Candidates[0]+b.Candidates[1] > o.Roots ||
				committed && b.Shortfall != b.Quota-b.DecisionTrees[0]-b.DecisionTrees[1] {
				return false
			}
			for k, n := range b.DecisionTrees {
				if n < 0 || n > b.Selected[k] || b.Selected[k] > b.Candidates[k] || !committed && n != 0 {
					return false
				}
			}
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
