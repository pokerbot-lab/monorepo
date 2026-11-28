package lab

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"pokerlab/internal/cfr"
	"pokerlab/internal/poker"
	"pokerlab/internal/wire"

	"github.com/parquet-go/parquet-go"
	"google.golang.org/protobuf/proto"
)

func TestTraversalCoverageCountsTreesAndRowsSeparately(t *testing.T) {
	row := func(hand, street int, actors ...int32) cfr.Example {
		t.Helper()
		obs := &wire.Observation{Globals: []int32{int32(street), 3, int32(hand)}, Legal: 3, ExactBlindClock: true}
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
	// Hand 1: two distinct flop decisions in the same tree. Hand 8:
	// first attempt missed; second gave one preflop decision.
	w := parquet.NewGenericWriter[cfr.Example](&payload)
	if _, err := w.Write([]cfr.Example{
		row(1, 1, 2, 0, 1, 0), row(1, 1, 2, 0, 1), row(1, 0, 2), row(8, 0),
	}); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	receipt := &wire.TraverseCounts{Examples: 4, RegretHandRoots: []uint64{1, 2, 0},
		RegretHandReached: []uint64{1, 1, 0}, RegretHandExamples: []uint64{3, 1, 0}}
	got, err := decodeCoverageShard(t.Context(), payload.Bytes(), 10, []int{1, 8, 8}, receipt)
	if err != nil {
		t.Fatal(err)
	}
	if x := got[1]; x.DecisionTrees != 1 || x.Streets != [4]uint64{1, 1, 0, 0} || x.Rows != [4]uint64{1, 2, 0, 0} {
		t.Fatalf("wrong first hand coverage: %+v", x)
	}
	if x := got[8]; x.Attempts != 2 || x.DecisionTrees != 1 || x.Streets != [4]uint64{1, 0, 0, 0} {
		t.Fatalf("wrong eighth hand coverage: %+v", x)
	}
	if _, err := decodeCoverageShard(t.Context(), payload.Bytes(), 10, []int{8, 8, 1}, receipt); err == nil {
		t.Fatal("accepted an impossible root ordering")
	}
}

func TestTraversalCoverageOnTheDashboardBeforeFitsCommit(t *testing.T) {
	const id = "run-12345"
	dir := t.TempDir()
	book := newCoverageBook(dir, id)
	report := traversalCoverage{Protocol: traversalCoverageVersion, Run: id, Generation: 10,
		Total: coverageLine{Attempts: 8192, Reached: 3601}, Hands: []handCoverage{{Hand: 1}}}
	if err := writeJSON(book.path(10), report); err != nil {
		t.Fatal(err)
	}
	m := NewMonitor(id, 19, nil)
	m.coverage = newCoverageBook(dir, id)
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
