package lab

import (
	"encoding/json"
	"fmt"
	"net/http/httptest"
	"testing"

	"pokerlab/internal/cfr"
	"pokerlab/internal/wire"
)

func decisionMonitorFixture(it int) (Generation, []DecisionLine) {
	g := Generation{Iteration: it, Population: &PopulationReport{FixedCohort: true}}
	var lines []DecisionLine
	for i := range 5 {
		name := fmt.Sprintf("line-%02d", i)
		sha := fmt.Sprintf("%064x", it*10+i)
		g.Population.Candidates = append(g.Population.Candidates, &PopulationCandidate{Member: &PopulationMember{
			Lineage: name, Advantage: &wire.Trained{Model: &wire.Model{Id: sha}}}})
		d := DecisionLine{Lineage: name, Advantage: sha}
		for j := range 14 {
			d.Decisions = append(d.Decisions, DecisionPrediction{Fixture: fmt.Sprintf("case-%d", j),
				Advantage: cfr.Distribution{0.5, 0.5}, AdvantageTop: 1}) // Must be regraded as a tie.
		}
		lines = append(lines, d)
	}
	return g, lines
}

func TestFixedDecisionHistoryPinsModelsAndShowsMissingRows(t *testing.T) {
	const run = "run-123"
	m := NewMonitor(run, 18, nil)
	b := &decisionBook{dir: t.TempDir(), run: run}
	m.decisions = b
	ref := DecisionAuditReport{Protocol: decisionAuditProtocol, Seed: DecisionAuditSeed, Blocks: DecisionAuditBlocks, Gap95PP: 2}
	for i := range 14 {
		ref.Fixtures = append(ref.Fixtures, DecisionCase{ID: fmt.Sprintf("case-%d", i), Players: 2 + i%2,
			Best: 1, Expected: 1, Actions: []DecisionAction{{Slot: 0, GapPP: 10}, {Slot: 1}}})
	}
	for i := 14; i <= 18; i++ {
		g, lines := decisionMonitorFixture(i)
		m.Add(g)
		target, _ := decisionTarget(run, g)
		report := ref
		if i == 15 {
			report.Fixtures = append([]DecisionCase(nil), ref.Fixtures...)
			report.Fixtures[0].Players = 3 // Valid in isolation, but incomparable.
		}
		if i == 16 {
			lines[0].Advantage = fmt.Sprintf("%064x", 999)
		}
		if i == 17 {
			continue // A not-yet-audited committed generation.
		}
		report.Cohorts = []DecisionCohort{{Run: run, Generation: i, DirectAdvantage: true, Lines: lines}}
		if err := writeJSON(b.path(target), report); err != nil {
			t.Fatal(err)
		}
	}
	w := httptest.NewRecorder()
	m.HTTP().ServeHTTP(w, httptest.NewRequest("GET", "/api/v1/decision-audits", nil))
	var got decisionAuditHistory
	if err := json.Unmarshal(w.Body.Bytes(), &got); err != nil || got.Protocol != decisionAuditProtocol || len(got.Generations) != 5 {
		t.Fatalf("invalid decision history: %+v / %v", got, err)
	}
	for i, r := range got.Generations {
		want := i == 0 || i == 4
		if (len(r.Lines) == 5) != want {
			t.Fatalf("unexpected decision receipt for G%d", r.Generation)
		}
		if want && (r.Lines[0].Decisions[0].AdvantageTop != -1 || r.Lines[0].Decisions[0].AdvantageLossPP != 5) {
			t.Fatal("did not regrade ties and loss against the shared fixture")
		}
	}
}
