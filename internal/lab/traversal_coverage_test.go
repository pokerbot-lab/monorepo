package lab

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/parquet-go/parquet-go"
	poker "github.com/pokerbot-lab/poker-core/game"
	coreobs "github.com/pokerbot-lab/poker-core/observation"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/cfr"
	"pokerlab/internal/wire"
)

func TestTraversalCoverageCountsTreesAndRowsSeparately(t *testing.T) {
	row := func(hand, street, players int, actors ...int32) cfr.Example {
		t.Helper()
		obs := &coreobs.Observation{Globals: make([]int32, 10), Legal: 3, ExactBlindClock: true}
		obs.Globals[0], obs.Globals[1], obs.Globals[2] = int32(street), int32(players), int32(hand)
		if hand == 8 {
			obs.Globals[9] = 10
		}
		for _, actor := range actors {
			obs.History = append(obs.History, actor, 1, 0, 20, 20, 40)
		}
		raw, err := proto.Marshal(obs)
		if err != nil {
			t.Fatal(err)
		}
		return cfr.Example{Observation: raw, Target: make([]float32, poker.ActionCount), Iteration: 10}
	}
	var payload bytes.Buffer
	// Hand 1: one 3-Max tree with two flop decisions, and one HU tree
	// with a river decision. Hand 8: first attempt missed.
	w := parquet.NewGenericWriter[cfr.Example](&payload)
	if _, err := w.Write([]cfr.Example{
		row(1, 1, 3, 2, 0, 1, 0), row(1, 1, 3, 2, 0, 1), row(1, 0, 3, 2),
		row(1, 3, 2, 0, 1), row(1, 0, 2), row(8, 0, 3),
	}); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	receipt := &wire.TraverseCounts{Examples: 6, RegretHandRoots: []uint64{2, 2, 0},
		RegretHandReached: []uint64{2, 1, 0}, RegretHandExamples: []uint64{5, 1, 0}}
	var branches cfr.ActionHistogram
	got, err := decodeCoverageShard(t.Context(), payload.Bytes(), 10, []int{1, 1, 8, 8}, receipt, &branches)
	if err != nil {
		t.Fatal(err)
	}
	if x := got[1]; x.DecisionTrees != 2 || x.Streets != [4]uint64{2, 1, 0, 1} || x.Rows != [4]uint64{2, 2, 0, 1} ||
		x.Formats != [2]uint64{1, 1} ||
		x.ByFormat != [2]streetFormatCoverage{
			{Streets: [4]uint64{1, 0, 0, 1}, Rows: [4]uint64{1, 0, 0, 1}},
			{Streets: [4]uint64{1, 1}, Rows: [4]uint64{1, 2}},
		} {
		t.Fatalf("wrong first hand coverage: %+v", x)
	}
	if x := got[8]; x.Attempts != 2 || x.DecisionTrees != 1 || x.Streets != [4]uint64{1, 0, 0, 0} {
		t.Fatalf("wrong eighth hand coverage: %+v", x)
	}
	if branches[1][0] != [poker.ActionCount+1]uint64{2, 1, 1} || branches[1][1] != [poker.ActionCount+1]uint64{2, 2} {
		t.Fatalf("legal branch counts or check/call buckets differ: %v", branches)
	}
	if _, err := decodeCoverageShard(t.Context(), payload.Bytes(), 10, []int{8, 8, 1, 1}, receipt, &branches); err == nil {
		t.Fatal("accepted an impossible root ordering")
	}
}

func TestTraversalCoverageRejectsFormatChangeWithinTree(t *testing.T) {
	var g decisionTreeCoverage
	history := []int32{0, 1, 0, 20, 20, 40}
	if last, err := g.visit(10, 2, 3, history); err != nil || last {
		t.Fatalf("invalid child decision: last=%v / %v", last, err)
	}
	if _, err := g.visit(10, 0, 2, nil); err == nil {
		t.Fatal("accepted a tournament-format change in one tree")
	}
}

func TestThreeMaxPotCoverageDistinguishesFoldedAndEligibleAllIn(t *testing.T) {
	g := make([]int32, 32)
	g[1] = 3
	g[17], g[21], g[25] = 190, 100, 190
	g[19], g[23], g[27] = 3, 2, 3
	if got := threeMaxPots(g); got != [2]bool{true, true} {
		t.Fatalf("missing contested side pot: %v", got)
	}
	g[25] = 100
	if got := threeMaxPots(g); got != [2]bool{true, false} {
		t.Fatalf("unmatched chips are not yet a contested side pot: %v", got)
	}
	g[25], g[27] = 190, 1
	if got := threeMaxPots(g); got != [2]bool{} {
		t.Fatalf("folded player is not eligible for the pot: %v", got)
	}
}

func TestMixedShardsDoNotLookLikeCompleteSampledActionHistory(t *testing.T) {
	var trace coverageActions
	trace.branches.Add(2, 3, 10, 1)
	var sampled cfr.TraversalActions
	sampled.TreeOpponents.Add(3, 0, 0, 1)
	w := &wire.TraversalActionCounts{PrefixHero: sampled.PrefixHero.Flatten(),
		PrefixOpponents: sampled.PrefixOpponents.Flatten(), TreeOpponents: sampled.TreeOpponents.Flatten()}
	trace.sample(w)
	trace.sample(nil) // resumed from an older binary
	var old coverageLine
	trace.seal(&old, 2)
	if old.Sampled || len(old.Actions) != 1 || old.Actions[0].Source != "branches" ||
		old.Actions[0].Street != "river" || old.Actions[0].Actions[2] != 1 {
		t.Fatalf("partial sampled data was treated as complete: %+v", old)
	}
	trace.sample(w)
	var current coverageLine
	trace.seal(&current, 2)
	if !current.Sampled || len(current.Actions) != 2 || current.Actions[1].Source != "tree-opponents" ||
		current.Actions[1].Street != "preflop" || current.Actions[1].Actions[1] != 2 {
		t.Fatalf("complete sampled data missing: %+v", current)
	}
}

func TestTraversalCoverageOnTheDashboardBeforeFitsCommit(t *testing.T) {
	const id = "run-12345"
	dir := t.TempDir()
	book := newCoverageBook(dir, id, nil)
	report := traversalCoverage{Protocol: traversalCoverageVersion, Run: id, Generation: 10, FormatStreets: true,
		Total: coverageLine{Attempts: 8192, Reached: 3601}, Hands: []handCoverage{{Hand: 1}}}
	if err := writeJSON(book.path(10), report); err != nil {
		t.Fatal(err)
	}
	m := NewMonitor(id, 19, nil)
	m.coverage = newCoverageBook(dir, id, nil)
	m.Stage(10, "train", "Advantage", "steps", 12288, nil)
	if x := m.live(); x.Committed != 0 || x.CoverageRevision != 1 {
		t.Fatalf("coverage should be live before first commit: %+v", x)
	}
	res := httptest.NewRecorder()
	m.HTTP().ServeHTTP(res, httptest.NewRequest(http.MethodGet, "/api/v1/traversal", nil))
	var body struct{ Generations []traversalCoverage }
	if err := json.Unmarshal(res.Body.Bytes(), &body); err != nil || res.Code != http.StatusOK ||
		len(body.Generations) != 1 || body.Generations[0].Generation != 10 || body.Generations[0].Total.Reached != 3601 {
		t.Fatalf("sealed pre-commit traversal missing: %s", res.Body.String())
	}
}

func TestTraversalMatricesAreSeparatedByLine(t *testing.T) {
	r := traversalCoverage{Lines: []coverageLine{
		{Line: "line-00", Attempts: 3, DecisionTrees: 2},
		{Line: "line-01", Attempts: 6, DecisionTrees: 3},
	}}
	a, b := make(coverageHands), make(coverageHands)
	a.add(handCoverage{Hand: 1, Attempts: 2, DecisionTrees: 1, Streets: [4]uint64{1, 1}})
	a.add(handCoverage{Hand: 3, Attempts: 1, DecisionTrees: 1, Streets: [4]uint64{1}})
	b.add(handCoverage{Hand: 1, Attempts: 4, DecisionTrees: 3, Streets: [4]uint64{3, 2, 0, 1}})
	b.add(handCoverage{Hand: 2, Attempts: 2})
	r.sealHands([]coverageHands{a, b})
	if r.Lines[0].Hands[1].Hand != 3 || r.Lines[1].Hands[1].Hand != 2 ||
		r.Lines[0].Hands[0].Streets != [4]uint64{1, 1, 0, 0} ||
		r.Lines[1].Hands[0].Streets != [4]uint64{3, 2, 0, 1} {
		t.Fatalf("mixed up lines: %+v", r.Lines)
	}
	if r.Total.Attempts != 9 || r.Total.DecisionTrees != 5 || len(r.Hands) != 3 ||
		r.Hands[0].Streets != [4]uint64{4, 3, 0, 1} {
		t.Fatalf("wrong aggregate derived from lines: %+v", r)
	}
}

func TestTraversalCoverageAggregateCanBeUpgraded(t *testing.T) {
	const id = "run-12345"
	dir := t.TempDir()
	book := newCoverageBook(dir, id, nil)
	old := traversalCoverage{Protocol: traversalCoverageActions, Run: id, Generation: 10, PrefixBank: true,
		Total: coverageLine{Attempts: 40960}}
	if err := writeJSON(book.legacyPath(10), old); err != nil {
		t.Fatal(err)
	}
	book = newCoverageBook(dir, id, nil)
	if book.has(10) || len(book.list()) != 1 {
		t.Fatal("old aggregate must remain visible but should be rebuilt from shards when available")
	}
	old.Protocol, old.FormatStreets = traversalCoverageVersion, true
	old.Lines = make([]coverageLine, 5)
	for i := range old.Lines {
		old.Lines[i].Hands = []handCoverage{{Hand: 1}}
	}
	if err := writeJSON(book.path(10), old); err != nil {
		t.Fatal(err)
	}
	if !newCoverageBook(dir, id, nil).has(10) {
		t.Fatal("complete line matrices were not recovered")
	}
	old.Generation = 100
	if err := writeJSON(book.path(old.Generation), old); err != nil {
		t.Fatal(err)
	}
	if !newCoverageBook(dir, id, nil).has(old.Generation) {
		t.Fatal("coverage beyond the legacy G64 horizon was not recovered")
	}
}

func TestTraversalCoverageKeepsFormatSumsSeparateInAggregate(t *testing.T) {
	r := traversalCoverage{Lines: make([]coverageLine, 2)}
	one, two := make(coverageHands), make(coverageHands)
	one.add(handCoverage{Hand: 7, DecisionTrees: 1, Formats: [2]uint64{0, 1}, Streets: [4]uint64{1, 1},
		Rows: [4]uint64{1, 2}, ByFormat: [2]streetFormatCoverage{{}, {Streets: [4]uint64{1, 1}, Rows: [4]uint64{1, 2}}}})
	two.add(handCoverage{Hand: 7, DecisionTrees: 2, Formats: [2]uint64{2}, Streets: [4]uint64{2, 0, 1},
		Rows: [4]uint64{4, 0, 3}, ByFormat: [2]streetFormatCoverage{{Streets: [4]uint64{2, 0, 1}, Rows: [4]uint64{4, 0, 3}}}})
	r.sealHands([]coverageHands{one, two})
	h := r.Hands[0]
	if h.Formats != [2]uint64{2, 1} || h.DecisionTrees != 3 || h.ByFormat[1].Rows != [4]uint64{1, 2} ||
		h.ByFormat[0].Rows != [4]uint64{4, 0, 3} || r.Lines[0].Hands[0].Formats[0] != 0 {
		t.Fatalf("wrong merged format coverage: %+v", h)
	}
	for i := range h.Streets {
		if h.Streets[i] != h.ByFormat[0].Streets[i]+h.ByFormat[1].Streets[i] ||
			h.Rows[i] != h.ByFormat[0].Rows[i]+h.ByFormat[1].Rows[i] {
			t.Fatalf("format sums do not equal the all-formats matrix on street %d: %+v", i, h)
		}
	}
}

func TestTraversalCoverageLoadsOnlyMatchingPinnedParent(t *testing.T) {
	dir := t.TempDir()
	sourceID, childID := "run-1234", "run-2345"
	source := newCoverageBook(filepath.Join(dir, sourceID), sourceID, nil)
	if err := os.Mkdir(source.dir, 0700); err != nil {
		t.Fatal(err)
	}
	const it = 25
	r := traversalCoverage{Protocol: traversalCoverageVersion, Run: sourceID, Generation: it,
		FormatStreets: true, Total: coverageLine{Attempts: 10, Rows: 5}, Lines: make([]coverageLine, 5)}
	p := &ChipParent{Run: sourceID, Generation: it, Lines: make([]ChipParentLine, 5)}
	for i := range r.Lines {
		r.Lines[i] = coverageLine{Line: "line-0" + string(rune('0'+i)), Rows: 1, Hands: []handCoverage{{Hand: 1}}}
		p.Lines[i].Rows = 1
	}
	if err := writeJSON(source.path(it), r); err != nil {
		t.Fatal(err)
	}
	got := newCoverageBook(filepath.Join(dir, childID), childID, p).list()
	if len(got) != 1 || !got[0].Parent || got[0].Run != sourceID || got[0].Generation != it {
		t.Fatalf("missing baseline report: %#v", got)
	}
	p.Lines[0].Rows++
	if got := newCoverageBook(filepath.Join(dir, childID), childID, p).list(); len(got) != 0 {
		t.Fatal("accepted a baseline that did not match the parent replay")
	}
}
