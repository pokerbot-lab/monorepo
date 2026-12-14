package vrrun

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"testing"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/ledger"
	"pokerlab/internal/vr"
)

func leagueBudgetFixture() Plan {
	p := LeagueProduction(20261201)
	p.League.OriginRun, p.League.Offset = "vr-v14", 122
	return p
}

func TestClippedLeagueFreezesCapsExplorationAndWholeEpochs(t *testing.T) {
	p := leagueBudgetFixture()
	if p.Version != 17 || p.League.Exploration != ([3]float64{.1, .1, .1}) || p.League.AdvantageISCap != 5 || p.League.RTargetCap != 8 ||
		p.AdvantageEpochs != (AdvantageEpochs{R: 8, Instant: 4}) || p.League.AttemptsPerLearner != 80_000 || p.Recipe.Episodes != 240_000 ||
		p.Recipe.ProtectedStarts != 12_000 || p.validateAdvantageEpochs() != nil {
		t.Fatalf("incorrect v17 contract: %+v", p)
	}
	for _, v := range []struct {
		head string
		rows int64
		step int
	}{{"R", 1124888, 552}, {"r", 562444, 276}} {
		got, rows, err := adaptiveFitSize(140611, 2048, budget(p.Recipe, v.head).Steps,
			p.AdvantageEpochs.forRole(v.head))
		if err != nil || got != v.step || rows != v.rows {
			t.Errorf("%s full fit: %d steps / %d rows: %v", v.head, got, rows, err)
		}
	}
	for _, change := range []func(*Plan){
		func(q *Plan) { q.League.Exploration[1] = .4 },
		func(q *Plan) { q.League.AdvantageISCap = 0 },
		func(q *Plan) { q.League.RTargetCap = 5 },
		func(q *Plan) { q.AdvantageEpochs.Instant = 3 },
		func(q *Plan) { q.AdvantageEpochs = AdvantageEpochs{} },
		func(q *Plan) { q.Version-- },
		func(q *Plan) { q.AdvantageEpochs.TailFifths = 1 },
	} {
		q := p
		change(&q)
		if q.validateAdvantageEpochs() == nil || q.validate(p) == nil {
			t.Fatalf("accepted a different v17 plan: %+v", q)
		}
	}
	w := &Worker{logicalBatch: true, referenceFit: true, partitionedPi: true, onePass: true, advantageEpochs: true, league: true}
	if _, err := (store{}).withWorker(t.Context(), w, poker.Rules{}, p, "", Runtime{}, 1, Generation{}); err == nil ||
		err.Error() != "this VR iteration requires cumulative target clipping support" {
		t.Fatalf("v17 must reject an older worker before dispatch: %v", err)
	}
}

func TestRetunedInstantChangesOnlyTheRequestedUnfrozenBoundary(t *testing.T) {
	base := leagueBudgetFixture()
	rt := Runtime{LeagueInstantFrom: 18}
	read := func(rt Runtime, previous Plan, iteration int) Plan {
		t.Helper()
		out, err := proposedIterationPlan(rt, previous, iteration)
		var got Plan
		if err != nil || json.Unmarshal(out, &got) != nil {
			t.Fatalf("bad plan at I%d: %v", iteration, err)
		}
		return got
	}
	if read(rt, base, 17) != base {
		t.Fatal("revision touched the preceding iteration")
	}
	next := read(rt, base, 18)
	want := base
	want.Version, want.AdvantageEpochs.Instant, want.Optimizer.InstantDecay = 18, 8, 1e-4
	if next != want || next.validateAdvantageEpochs() != nil ||
		next.Optimizer.forRole("r").Decay != 1e-4 || next.Optimizer.forRole("R").Decay != 1e-5 ||
		next.Optimizer.forRole("Q").Decay != base.Optimizer.forRole("Q").Decay {
		t.Fatalf("unexpected r-fit revision: %+v", next)
	}
	if read(Runtime{}, next, 19) != next || read(rt, next, 19) != next || base.validate(next) == nil {
		t.Fatal("applied revision was not durable and one-way")
	}
	if _, err := proposedIterationPlan(rt, base, 19); err == nil {
		t.Fatal("missed boundary must not be silently applied later")
	}
	raw, err := json.Marshal(base)
	if err != nil || bytes.Contains(raw, []byte(`"InstantDecay"`)) {
		t.Fatalf("old decay override changed the v17 seal: %v", err)
	}
}

func TestRetunedInstantPreservesFrozenPlan(t *testing.T) {
	dsn := os.Getenv("POKERLAB_VR_TEST_DSN")
	if dsn == "" {
		t.Skip("requires private PostgreSQL")
	}
	ctx := t.Context()
	id := fmt.Sprintf("vr-it-quota-%d", time.Now().UnixNano())
	open := func() *ledger.Store {
		t.Helper()
		s, err := ledger.Open(ctx, dsn)
		if err != nil {
			t.Fatal(err)
		}
		if err := s.Own(ctx, id); err != nil {
			s.Close()
			t.Fatal(err)
		}
		return s
	}
	base := leagueBudgetFixture()
	rules, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	ruleBytes, err := json.Marshal(rules)
	if err != nil {
		t.Fatal(err)
	}
	options, err := json.Marshal(base)
	if err != nil {
		t.Fatal(err)
	}
	s := open()
	defer s.Close()
	if err := s.Create(ctx, ledger.Run{ID: id, Version: vr.Protocol, Directory: id, Rules: ruleBytes, Options: options}); err != nil {
		t.Fatal(err)
	}
	first, err := s.VRIterationPlan(ctx, 1, func() ([]byte, error) { return proposedIterationPlan(Runtime{}, base, 1) })
	if err != nil {
		t.Fatal(err)
	}
	s.Close()

	s = open()
	defer s.Close()
	rt := Runtime{LeagueInstantFrom: 2}
	propose := func() ([]byte, error) { return proposedIterationPlan(rt, base, 2) }
	resumed, err := s.VRIterationPlan(ctx, 1, func() ([]byte, error) { return proposedIterationPlan(rt, base, 1) })
	if err != nil || !bytes.Equal(first, resumed) {
		t.Fatalf("changed or lost the already frozen plan: %v", err)
	}
	if err := s.Publish(ctx, 1, []byte(`{}`)); err != nil {
		t.Fatal(err)
	}
	upgraded, err := s.VRIterationPlan(ctx, 2, propose)
	var next Plan
	if err != nil || json.Unmarshal(upgraded, &next) != nil || next != base.withRetunedInstant() {
		t.Fatalf("did not retune the first unfrozen plan: %v", err)
	}
	s.Close()

	s = open()
	defer s.Close()
	resumed, err = s.VRIterationPlan(ctx, 2, func() ([]byte, error) { return proposedIterationPlan(Runtime{}, base, 2) })
	if err != nil || !bytes.Equal(resumed, upgraded) {
		t.Fatalf("retuned plan not retained on a resume without the flag: %v", err)
	}
}
