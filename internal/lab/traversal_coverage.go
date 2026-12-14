package lab

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"sync"

	"github.com/parquet-go/parquet-go"
	poker "github.com/pokerbot-lab/poker-core/game"
	coreobs "github.com/pokerbot-lab/poker-core/observation"
	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/cfr"
	"pokerlab/internal/ledger"
	"pokerlab/internal/objectstore"
	"pokerlab/internal/traverse"
	"pokerlab/internal/wire"
)

const (
	traversalCoverageVersion   = "chip-ev-traversal-coverage-v4"
	traversalCoverageActions   = "chip-ev-traversal-coverage-v3"
	traversalCoverageMatrices  = "chip-ev-traversal-coverage-v2"
	traversalCoverageAggregate = "chip-ev-traversal-coverage-v1"
)

type handCoverage struct {
	Hand              int                     `json:"hand"`
	Attempts          uint64                  `json:"attempts"`
	DecisionTrees     uint64                  `json:"decision_trees"`
	Formats           [2]uint64               `json:"decision_trees_hu_3max,omitzero"`
	Streets           [4]uint64               `json:"street_trees"`
	Rows              [4]uint64               `json:"street_rows"`
	ByFormat          [2]streetFormatCoverage `json:"street_coverage_hu_3max,omitzero"`
	Pots              [2]streetFormatCoverage `json:"three_way_side_pot_coverage,omitzero"`
	PotTrees          [2]uint64               `json:"three_way_side_pot_trees,omitzero"`
	ThreeMaxTarget    int                     `json:"three_max_target,omitempty"`
	ThreeMaxShortfall int                     `json:"three_max_shortfall,omitempty"`
	ExtraSelected     int                     `json:"extra_3max_selected,omitempty"`
	Pruned            [2]int                  `json:"pruned_hu_3max,omitzero"`
	PrunedEmpty       int                     `json:"pruned_empty,omitempty"`
}

type streetFormatCoverage struct {
	Streets [4]uint64 `json:"street_trees"`
	Rows    [4]uint64 `json:"street_rows"`
}

type coverageLine struct {
	Line          string               `json:"line"`
	Attempts      uint64               `json:"attempts"`
	Reached       uint64               `json:"reached"`
	DecisionTrees uint64               `json:"decision_trees"`
	Rows          uint64               `json:"rows"`
	Nodes         uint64               `json:"nodes"`
	Leaves        uint64               `json:"settled_leaves"`
	Aborted       uint64               `json:"aborted"`
	Hands         []handCoverage       `json:"hands,omitempty"`
	Actions       []MonitorActionGroup `json:"traversal_actions,omitempty"`
	Sampled       bool                 `json:"sampled_actions_complete,omitempty"`
	ExtraPrefixes int                  `json:"extra_3max_prefixes,omitempty"`
}

type traversalCoverage struct {
	Protocol      string         `json:"protocol"`
	Run           string         `json:"run"`
	Generation    int            `json:"generation"`
	Parent        bool           `json:"parent,omitempty"`
	Shards        int            `json:"sha_verified_shards"`
	PrefixBank    bool           `json:"prefix_bank,omitempty"`
	FormatStreets bool           `json:"format_streets_available,omitempty"`
	PotCoverage   bool           `json:"pot_coverage_available,omitempty"`
	Total         coverageLine   `json:"total"`
	Hands         []handCoverage `json:"hands"`
	Lines         []coverageLine `json:"lines"`
}

// Coverage lives separately from the training manifest: it is available when
// regret is sealed (not after the fits) and survives expiry of its Parquet.
type coverageBook struct {
	dir, run string
	mu       sync.RWMutex
	reports  map[int]traversalCoverage
	changes  int
}

func newCoverageBook(dir, run string, parent *ChipParent) *coverageBook {
	book := &coverageBook{dir: dir, run: run, reports: make(map[int]traversalCoverage)}
	for it := 1; it <= maxDirectChipGeneration; it++ {
		if report, ok := book.read(it); ok {
			book.remember(report)
		}
	}
	if parent != nil && parent.Run != run && supervisedRunID.MatchString(parent.Run) && parent.Generation > 0 {
		source := coverageBook{dir: filepath.Join(filepath.Dir(dir), parent.Run), run: parent.Run}
		if report, ok := source.read(parent.Generation); ok && report.matchesParent(parent) {
			report.Parent = true
			book.remember(report)
		}
	}
	return book
}

func (b *coverageBook) read(it int) (traversalCoverage, bool) {
	for _, path := range []string{b.path(it), b.legacyPath(it)} {
		raw, err := os.ReadFile(path)
		if err != nil {
			continue
		}
		var r traversalCoverage
		if json.Unmarshal(raw, &r) == nil && supportedTraversalCoverage(r.Protocol) &&
			(r.Protocol != traversalCoverageVersion || r.formatCoverageConsistent()) &&
			r.Run == b.run && r.Generation == it && !r.Parent && r.Total.Attempts > 0 {
			return r, true
		}
	}
	return traversalCoverage{}, false
}

func (r traversalCoverage) matchesParent(p *ChipParent) bool {
	if len(p.Lines) != 5 || len(r.Lines) != len(p.Lines) {
		return false
	}
	var rows uint64
	for i, line := range r.Lines {
		if line.Line != fmt.Sprintf("line-%02d", i) || len(line.Hands) == 0 || line.Rows != p.Lines[i].Rows || line.Rows == 0 {
			return false
		}
		rows += line.Rows
	}
	return rows == r.Total.Rows
}

func (b *coverageBook) remember(r traversalCoverage) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.reports[r.Generation].complete() {
		return
	}
	b.reports[r.Generation] = r
	b.changes++
}

func (r traversalCoverage) formatCoverageConsistent() bool {
	if !r.FormatStreets {
		return false
	}
	check := func(hands []handCoverage) bool {
		for _, h := range hands {
			if h.DecisionTrees != h.Formats[0]+h.Formats[1] {
				return false
			}
			for i, n := range h.Streets {
				if n != h.ByFormat[0].Streets[i]+h.ByFormat[1].Streets[i] ||
					h.Rows[i] != h.ByFormat[0].Rows[i]+h.ByFormat[1].Rows[i] {
					return false
				}
				for k, pot := range h.Pots {
					if pot.Rows[i] > h.ByFormat[1].Rows[i] || pot.Streets[i] > h.ByFormat[1].Streets[i] ||
						pot.Streets[i] > h.PotTrees[k] || h.PotTrees[k] > h.Formats[1] {
						return false
					}
				}
			}
		}
		return true
	}
	return check(r.Hands) && !slices.ContainsFunc(r.Lines, func(l coverageLine) bool { return !check(l.Hands) })
}

func (b *coverageBook) path(it int) string {
	// A still-running v3 training binary writes its own report. Keep the
	// reader's richer result in a different file so it cannot be overwritten.
	return filepath.Join(b.dir, fmt.Sprintf("traversal-coverage-by-format-g%04d.json", it))
}

func (b *coverageBook) legacyPath(it int) string {
	return filepath.Join(b.dir, fmt.Sprintf("traversal-coverage-g%04d.json", it))
}

func supportedTraversalCoverage(version string) bool {
	return version == traversalCoverageVersion || version == traversalCoverageActions ||
		version == traversalCoverageMatrices || version == traversalCoverageAggregate
}

func (b *coverageBook) has(it int) bool {
	b.mu.RLock()
	defer b.mu.RUnlock()
	return b.reports[it].complete()
}

func (r traversalCoverage) complete() bool {
	return r.Protocol == traversalCoverageVersion && r.FormatStreets && len(r.Lines) == 5 &&
		!slices.ContainsFunc(r.Lines, func(l coverageLine) bool { return len(l.Hands) == 0 })
}

func (b *coverageBook) revision() int {
	b.mu.RLock()
	defer b.mu.RUnlock()
	return b.changes
}

func (b *coverageBook) list() []traversalCoverage {
	b.mu.RLock()
	defer b.mu.RUnlock()
	out := make([]traversalCoverage, 0, len(b.reports))
	for _, report := range b.reports {
		out = append(out, report)
	}
	slices.SortFunc(out, func(a, b traversalCoverage) int { return a.Generation - b.Generation })
	return out
}

func (b *coverageBook) collect(ctx context.Context, o Options, osrc *objectstore.Store, it int) (bool, error) {
	if b.has(it) {
		return true, nil
	}
	if osrc == nil || o.MatchedHandLeaf != cfr.MatchedChip || o.PopulationSize != 5 || o.Roots < 1 ||
		o.ShardSize < 1 || it <= o.baseGeneration() || it > o.Iterations {
		return false, fmt.Errorf("invalid Chip EV coverage scope")
	}
	if report, ok := b.read(it); ok && report.complete() {
		b.remember(report)
		return true, nil
	}
	dsn := os.Getenv("POKERLAB_POSTGRES_DSN")
	if dsn == "" {
		return false, fmt.Errorf("coverage requires POKERLAB_POSTGRES_DSN")
	}
	tasks, err := ledger.ReadRegretTasks(ctx, dsn, b.run, it)
	if err != nil {
		return false, err
	}
	perLine := (o.Roots-1)/o.ShardSize + 1
	want := perLine * o.PopulationSize
	if len(tasks) < want {
		return false, nil // the generation is still collecting
	}
	if len(tasks) != want {
		return false, fmt.Errorf("G%d: got %d sealed shards, expected %d", it, len(tasks), want)
	}
	report := traversalCoverage{Protocol: traversalCoverageVersion, Run: b.run, Generation: it, Shards: want,
		PrefixBank: o.PrefixBank, FormatStreets: true, PotCoverage: true, Lines: make([]coverageLine, o.PopulationSize)}
	byLine := make([]coverageHands, o.PopulationSize)
	actions := make([]coverageActions, o.PopulationSize)
	for i := range byLine {
		byLine[i] = make(coverageHands)
	}
	var prefix *PrefixBankReport
	if o.PrefixBank {
		bank, err := ledger.ReadPrefixBankTask(ctx, dsn, b.run, it)
		if err != nil {
			return false, err
		}
		if !fixedTaskArtifact(bank.Name, prefixBankKey(it), ".json") || !curveDigest(bank.Digest) || bank.Bytes > 64<<20 {
			return false, fmt.Errorf("invalid prefix bank receipt")
		}
		var data bytes.Buffer
		if err := osrc.StreamVerified(ctx, bank.Artifact, &data); err != nil {
			return false, err
		}
		var saved struct{ Report PrefixBankReport }
		if err := json.Unmarshal(data.Bytes(), &saved); err != nil {
			return false, err
		}
		if !validPrefixBankReport(&saved.Report, o, false) {
			return false, fmt.Errorf("invalid prefix bank action coverage")
		}
		prefix = &saved.Report
		for i, l := range saved.Report.Lines {
			copy(actions[i].sampled[0][:], l.PrefixHero)
			copy(actions[i].sampled[1][:], l.PrefixOpponents)
			report.Lines[i].ExtraPrefixes = l.ExtraPrefixes
		}
	}
	roster := make([]*wire.Model, o.PopulationSize) // Only the root seed and seat matter for coverage.
	for i, task := range tasks {
		slot, part := i/perLine, i%perLine
		key := fmt.Sprintf("p%04d-learner-%02d-regret-%04d-%05d", it, slot, it, part)
		if task.Key != key || !fixedTaskArtifact(task.Name, key, ".parquet") || !curveDigest(task.Digest) ||
			task.Bytes <= 0 || task.Bytes > 64<<20 {
			return false, fmt.Errorf("unexpected regret shard %q", task.Name)
		}
		var counts wire.TraverseCounts
		if err := protojson.Unmarshal(task.Result, &counts); err != nil {
			return false, fmt.Errorf("%s: %w", key, err)
		}
		start, end := part*o.ShardSize, min((part+1)*o.ShardSize, o.Roots)
		if err := validateCoverageReceipt(&counts, end-start); err != nil {
			return false, fmt.Errorf("%s: %w", key, err)
		}
		sequence := make([]int, end-start)
		if err := traverse.CheckBankedHandReceipt(&wire.TraverseJob{BankedHandRegret: o.PrefixBank}, &counts); err != nil {
			return false, fmt.Errorf("%s: %w", key, err)
		}
		if o.PrefixBank {
			for i, h := range counts.BankedTargets {
				sequence[i] = int(h)
			}
		} else {
			for i := start; i < end; i++ {
				root, _ := populationRoot(o.Seed, 850, it, slot, i, nil, roster)
				sequence[i-start] = cfr.MatchedHandTarget(root.seed, root.seat)
			}
		}
		var data bytes.Buffer
		if err := osrc.StreamVerified(ctx, task.Artifact, &data); err != nil {
			return false, err
		}
		shard, err := decodeCoverageShard(ctx, data.Bytes(), it, sequence, &counts, &actions[slot].branches)
		if err != nil {
			return false, fmt.Errorf("%s: %w", key, err)
		}
		var treeCount uint64
		for _, h := range shard {
			byLine[slot].add(*h)
			treeCount += h.DecisionTrees
		}
		line := &report.Lines[slot]
		actions[slot].sample(counts.TraversalActions)
		line.Line = fmt.Sprintf("line-%02d", slot)
		line.add(coverageLine{
			Attempts: counts.Roots, Reached: sumCoverage(counts.RegretHandReached), DecisionTrees: treeCount,
			Rows: counts.Examples, Nodes: counts.Nodes, Leaves: counts.MatchedHand.SettledLeaves, Aborted: counts.MatchedHand.AbortedRoots,
		})
	}
	if prefix != nil {
		for l, line := range prefix.Lines {
			for _, bin := range line.Bins {
				if bin.ThreeMaxTarget == 0 && bin.Pruned == [2]int{} && bin.PrunedEmpty == 0 {
					continue
				}
				h := byLine[l][bin.Hand]
				if h == nil {
					if bin.Quota > 0 {
						return false, fmt.Errorf("missing scheduled coverage quota on hand %d", bin.Hand)
					}
					h = &handCoverage{Hand: bin.Hand}
					byLine[l][bin.Hand] = h
				}
				h.ThreeMaxTarget = bin.ThreeMaxTarget
				h.ThreeMaxShortfall = max(0, bin.ThreeMaxTarget-int(h.Formats[1]))
				h.ExtraSelected = bin.ExtraSelected
				h.Pruned, h.PrunedEmpty = bin.Pruned, bin.PrunedEmpty
			}
		}
	}
	report.sealHands(byLine)
	if !report.formatCoverageConsistent() {
		return false, fmt.Errorf("G%d: HU and 3-Max do not add up to the full coverage", it)
	}
	for i := range report.Lines {
		actions[i].seal(&report.Lines[i], perLine)
	}
	if err := writeJSON(b.path(it), report); err != nil {
		return false, err
	}
	b.remember(report)
	return true, nil
}

type coverageActions struct {
	branches cfr.ActionHistogram
	sampled  [3][cfr.ActionHistogramSize]uint64
	shards   int
}

func (a *coverageActions) sample(w *wire.TraversalActionCounts) {
	if w == nil {
		return
	}
	a.shards++
	for i, counts := range [][]uint64{w.PrefixHero, w.PrefixOpponents, w.TreeOpponents} {
		for k, n := range counts {
			a.sampled[i][k] += n
		}
	}
}

func (a *coverageActions) seal(line *coverageLine, shards int) {
	add := func(source string, counts []uint64) {
		k := 0
		for _, format := range []string{"hu", "3max"} {
			for _, street := range monitorStreets {
				g := MonitorActionGroup{Format: format, Street: street, Source: source}
				for i := range g.Actions {
					g.Actions[i] = float64(counts[k])
					g.Decisions += counts[k]
					k++
				}
				if g.Decisions > 0 {
					line.Actions = append(line.Actions, g)
				}
			}
		}
	}
	add("branches", a.branches.Flatten())
	// A resumed generation can mix old and new shards. Never show partial
	// sampled frequencies as if they described the whole traversal.
	if a.shards == shards {
		line.Sampled = true
		for i, source := range []string{"prefix-hero", "prefix-opponents", "tree-opponents"} {
			add(source, a.sampled[i][:])
		}
	}
}

type coverageHands map[int]*handCoverage

func (m coverageHands) add(h handCoverage) {
	total := m[h.Hand]
	if total == nil {
		m[h.Hand] = &h
		return
	}
	total.Attempts += h.Attempts
	total.DecisionTrees += h.DecisionTrees
	total.ThreeMaxTarget += h.ThreeMaxTarget
	total.ThreeMaxShortfall += h.ThreeMaxShortfall
	total.ExtraSelected += h.ExtraSelected
	total.PrunedEmpty += h.PrunedEmpty
	for i, n := range h.Formats {
		total.Formats[i] += n
		total.PotTrees[i] += h.PotTrees[i]
		total.Pruned[i] += h.Pruned[i]
	}
	for i, n := range h.Streets {
		total.Streets[i] += n
		total.Rows[i] += h.Rows[i]
		for k, format := range h.ByFormat {
			total.ByFormat[k].Streets[i] += format.Streets[i]
			total.ByFormat[k].Rows[i] += format.Rows[i]
			total.Pots[k].Streets[i] += h.Pots[k].Streets[i]
			total.Pots[k].Rows[i] += h.Pots[k].Rows[i]
		}
	}
}

func (m coverageHands) sorted() []handCoverage {
	out := make([]handCoverage, 0, len(m))
	for _, h := range m {
		out = append(out, *h)
	}
	slices.SortFunc(out, func(a, b handCoverage) int { return a.Hand - b.Hand })
	return out
}

func (r *traversalCoverage) sealHands(byLine []coverageHands) {
	all := make(coverageHands)
	for i, hands := range byLine {
		r.Lines[i].Hands = hands.sorted()
		r.Total.add(r.Lines[i])
		for _, h := range r.Lines[i].Hands {
			all.add(h)
		}
	}
	r.Hands = all.sorted()
}

func (l *coverageLine) add(x coverageLine) {
	l.Attempts += x.Attempts
	l.Reached += x.Reached
	l.DecisionTrees += x.DecisionTrees
	l.Rows += x.Rows
	l.Nodes += x.Nodes
	l.Leaves += x.Leaves
	l.Aborted += x.Aborted
	l.ExtraPrefixes += x.ExtraPrefixes
}

func sumCoverage(x []uint64) (out uint64) {
	for _, n := range x {
		out += n
	}
	return
}

func validateCoverageReceipt(c *wire.TraverseCounts, roots int) error {
	j := &wire.TraverseJob{MatchedHandLeaf: cfr.MatchedChip}
	if c.Roots != uint64(roots) || len(c.RegretHandRoots) != 3 || len(c.RegretHandExamples) != 3 {
		return fmt.Errorf("invalid shard coverage dimensions")
	}
	return traverse.CheckMatchedHandReceipt(j, c)
}

func decodeCoverageShard(ctx context.Context, data []byte, it int, sequence []int, receipt *wire.TraverseCounts,
	branches *cfr.ActionHistogram,
) (map[int]*handCoverage, error) {
	file, err := parquet.OpenFile(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		return nil, err
	}
	if file.NumRows() != int64(receipt.Examples) {
		return nil, fmt.Errorf("Parquet row count differs from receipt")
	}
	p := parquet.NewGenericReader[cfr.Example](file)
	defer p.Close()
	hands := make(map[int]*handCoverage)
	var attempts, reached, rows [3]uint64
	for _, hand := range sequence {
		if hands[hand] == nil {
			hands[hand] = &handCoverage{Hand: hand}
		}
		hands[hand].Attempts++
		attempts[cfr.RegretHandBand(hand)]++
	}
	banked := len(receipt.BankedTargets) > 0
	var group decisionTreeCoverage
	next := 0
	batch := make([]cfr.Example, 256)
	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		n, err := p.Read(batch)
		for _, row := range batch[:n] {
			var obs coreobs.Observation
			if row.Iteration != int32(it) || len(row.Target) != poker.ActionCount ||
				proto.Unmarshal(row.Observation, &obs) != nil || len(obs.Globals) < 10 ||
				!obs.ExactBlindClock || obs.Legal == 0 || obs.Legal >= 1<<poker.ActionCount || len(obs.History)%6 != 0 {
				return nil, fmt.Errorf("invalid decision observation")
			}
			h, street, players, toCall := int(obs.Globals[2]), int(obs.Globals[0]), int(obs.Globals[1]), int(obs.Globals[9])
			entry := hands[h]
			if entry == nil || street < 0 || street >= 4 || players < 2 || players > 3 || toCall < 0 {
				return nil, fmt.Errorf("decision outside the scheduled hand, street or format")
			}
			for slot := range poker.ActionCount {
				if obs.Legal&(1<<slot) != 0 {
					branches.Add(players, street, toCall, slot)
				}
			}
			rows[cfr.RegretHandBand(h)]++
			entry.Rows[street]++
			format := players - 2
			entry.ByFormat[format].Rows[street]++
			for k, seen := range threeMaxPots(obs.Globals) {
				if seen {
					entry.Pots[k].Rows[street]++
					group.pots[k] |= 1 << street
				}
			}
			end, err := group.visit(h, street, players, obs.History)
			if err != nil {
				return nil, err
			}
			if end {
				if banked {
					for next < len(sequence) && receipt.BankedDecisionPlayers[next] == 0 {
						next++
					}
					if next == len(sequence) || sequence[next] != h || receipt.BankedDecisionPlayers[next] != uint32(players) {
						return nil, fmt.Errorf("banked decision tree disagrees with its assigned hand or format")
					}
				} else {
					for next < len(sequence) && sequence[next] != h {
						next++
					}
					if next == len(sequence) {
						return nil, fmt.Errorf("decision trees are out of root order")
					}
				}
				next++
				reached[cfr.RegretHandBand(h)]++
				entry.DecisionTrees++
				entry.Formats[format]++
				for k, mask := range group.pots {
					if mask != 0 {
						entry.PotTrees[k]++
					}
					for s := range entry.Streets {
						if mask&(1<<s) != 0 {
							entry.Pots[k].Streets[s]++
						}
					}
				}
				for s := range entry.Streets {
					if group.streets&(1<<s) != 0 {
						entry.Streets[s]++
						entry.ByFormat[format].Streets[s]++
					}
				}
				group = decisionTreeCoverage{}
			}
		}
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, err
		}
	}
	if group.hand != 0 || attempts != [3]uint64(receipt.RegretHandRoots) || rows != [3]uint64(receipt.RegretHandExamples) {
		return nil, fmt.Errorf("decision coverage disagrees with receipt")
	}
	for band, n := range reached {
		if n > receipt.RegretHandReached[band] {
			return nil, fmt.Errorf("more decision trees than reached hands")
		}
	}
	if banked {
		for _, n := range receipt.BankedDecisionPlayers[next:] {
			if n != 0 {
				return nil, fmt.Errorf("banked decision tree is missing from Parquet")
			}
		}
	}
	return hands, nil
}

// Mutually non-exclusive: all three still eligible (live or all-in),
// and an already contested side pot (two eligible players have committed
// chips above a third, all-in player's cap). Neither includes folded seats.
func threeMaxPots(g []int32) [2]bool {
	if len(g) < 28 || g[1] != 3 || g[19] < 2 || g[23] < 2 || g[27] < 2 {
		return [2]bool{}
	}
	for seat := range 3 {
		i := 17 + 4*seat
		if g[i+2] == 2 && g[i] > 0 && g[i] < g[17+4*((seat+1)%3)] && g[i] < g[17+4*((seat+2)%3)] {
			return [2]bool{true, true}
		}
	}
	return [2]bool{true, false}
}

type decisionTreeCoverage struct {
	hand    int
	players int
	streets uint8
	pots    [2]uint8
	prefix  []int32
}

// On a Chip EV root the tree is written child-first; its last observation
// is the hero's first decision. All descendants share exactly the same
// action prefix up to (but excluding) the first hero action.
func (g *decisionTreeCoverage) visit(hand, street, players int, history []int32) (bool, error) {
	g.streets |= 1 << street
	if g.hand != 0 && g.hand != hand {
		return false, fmt.Errorf("decision tree crossed its target hand")
	}
	if g.players != 0 && g.players != players {
		return false, fmt.Errorf("decision tree changed tournament format within the hand")
	}
	g.players = players
	for i := 0; i < len(history); i += 6 {
		if history[i] != 0 {
			continue
		}
		if g.hand == 0 {
			g.hand, g.prefix = hand, history[:i]
		} else if !slices.Equal(g.prefix, history[:i]) {
			return false, fmt.Errorf("decision tree changed its first action prefix")
		}
		return false, nil
	}
	if g.hand != 0 && !slices.Equal(g.prefix, history) {
		return false, fmt.Errorf("decision tree root does not match its action prefix")
	}
	return true, nil
}
