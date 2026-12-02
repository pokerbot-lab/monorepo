package vrrun

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"pokerlab/internal/poker"
)

func TestPaperBatchRevision(t *testing.T) {
	base, paper := Production(5551), PaperProduction(5551)
	if err := paper.validate(base); err != nil {
		t.Fatal(err)
	}
	if paper.AdvBatch != 2048 || paper.QBatch != 2048 || paper.PiBatch != 2048 || paper.MicroBatch != 64 ||
		paper.Recipe.R.Steps != 750 || paper.Recipe.Instant.Steps != 750 || paper.Recipe.Q.Steps != 10000 || paper.Recipe.Pi.Steps != 5000 ||
		paper.Recipe.Iterations != 10000 || paper.Recipe.Episodes != 10000 {
		t.Fatalf("bad production budget: %+v", paper)
	}
	file := filepath.Join(t.TempDir(), "revision.json")
	if err := os.WriteFile(file, []byte(`{"Version":2,"AdvBatch":2048,"QBatch":2048,"PiBatch":2048,"MicroBatch":64,"Recipe":{"Q":{"Steps":10000}}}`), 0600); err != nil {
		t.Fatal(err)
	}
	for _, before := range []Plan{base, paper} {
		raw, err := proposedPlan(file, before)
		var got Plan
		if err != nil || json.Unmarshal(raw, &got) != nil || got != paper {
			t.Fatalf("revision differs from production profile: %s (%v)", raw, err)
		}
	}
	for _, alter := range []func(*Plan){
		func(p *Plan) { p.Version = 1 },
		func(p *Plan) { p.AdvBatch = 2047 },
		func(p *Plan) { p.Recipe.Q.Steps = 1000 },
		func(p *Plan) { p.Recipe.R.Steps++ },
		func(p *Plan) { p.Recipe.Episodes++ },
		func(p *Plan) { p.Recipe.Q.Width += 32 },
		func(p *Plan) { p.MicroBatch = 0 },
	} {
		bad := paper
		alter(&bad)
		if err := bad.validate(base); err == nil {
			t.Fatalf("accepted invalid migration: %+v", bad)
		}
	}
	base.Version = 3
	if err := base.validate(paper); err == nil {
		t.Fatal("resumed v1 fits after the one-way migration")
	}
}

func TestHistoricalPlanSHA(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	// Committed by the historical v1 coordinator before adding logical batches.
	want := "d2b92dde96b331d3c3341583277c08dc3a9eeadc0667acc475a7a86fd72db6fd"
	got, err := descriptor(rules, Production(20261201))
	if err != nil || got != want {
		t.Fatalf("changed historical plan hash: got %s want %s (%v)", got, want, err)
	}
}

func TestTunedBatchRevision(t *testing.T) {
	base, paper, tuned := Production(5551), PaperProduction(5551), TunedProduction(5551)
	if err := tuned.validate(paper); err != nil {
		t.Fatal(err)
	}
	if tuned.Recipe.Q.Steps != 5000 || tuned.Recipe.Pi.Steps != 5000 ||
		tuned.Recipe.R.Steps != 750 || tuned.Recipe.Instant.Steps != 750 ||
		tuned.MicroBatch != 128 || tuned.AdvBatch != 2048 || tuned.QBatch != 2048 || tuned.PiBatch != 2048 {
		t.Fatalf("bad tuned production budget: %+v", tuned)
	}
	file := filepath.Join(t.TempDir(), "revision.json")
	if err := os.WriteFile(file, []byte(`{"Version":3,"MicroBatch":128,"Recipe":{"Q":{"Steps":5000}}}`), 0600); err != nil {
		t.Fatal(err)
	}
	for _, before := range []Plan{paper, tuned} {
		raw, err := proposedPlan(file, before)
		var got Plan
		if err != nil || json.Unmarshal(raw, &got) != nil || got != tuned {
			t.Fatalf("revision differs from tuned production profile: %s (%v)", raw, err)
		}
	}
	if _, err := proposedPlan(file, base); err == nil {
		t.Fatal("skipped the historical v1→v2 migration")
	}
	for _, alter := range []func(*Plan){
		func(p *Plan) { p.Version = paper.Version },
		func(p *Plan) { p.Recipe.Q.Steps = 4999 },
		func(p *Plan) { p.Recipe.Pi.Steps = 4999 },
		func(p *Plan) { p.Recipe.Q.Width += 32 },
		func(p *Plan) { p.MicroBatch = 0 },
		func(p *Plan) { p.PiBatch = 1024 },
	} {
		bad := tuned
		alter(&bad)
		if err := bad.validate(paper); err == nil {
			t.Fatalf("accepted invalid v3 migration: %+v", bad)
		}
	}
	paper.Version = 4
	if err := paper.validate(tuned); err == nil {
		t.Fatal("rewound the Q training budget")
	}
}

func TestManualStrategyRevision(t *testing.T) {
	before := TunedProduction(5551)
	after := ManualProduction(5551)
	if !after.ManualPi || after.Version != before.Version+1 || after.Recipe != before.Recipe {
		t.Fatal("manual publication changed a network budget")
	}
	if err := after.validate(before); err != nil {
		t.Fatal(err)
	}
	before.Version = after.Version + 1
	if err := before.validate(after); err == nil {
		t.Fatal("accepted restoring online Pi without a predecessor")
	}
}

func TestReferenceFitRevision(t *testing.T) {
	v3, v4, next := TunedProduction(5551), ManualProduction(5551), ReferenceProduction(5551)
	if !next.ManualPi || !next.ReferenceFit || next.Version != 5 || next.Recipe.Q.Steps != 1000 ||
		next.MicroBatch != 512 || next.AdvBatch != 2048 || next.QBatch != 2048 || next.PiBatch != 2048 || next.LearningRate != .001 {
		t.Fatal("bad reference fit plan")
	}
	for _, before := range []Plan{v3, v4, next} {
		if err := next.validate(before); err != nil {
			t.Fatalf("v%d→v5: %v", before.Version, err)
		}
	}
	wrong := next
	wrong.MicroBatch = 256
	if err := wrong.validate(v3); err == nil {
		t.Fatal("accepted a different microbatch for reference fits")
	}
	wrong = v4
	wrong.Version = 6
	if err := wrong.validate(next); err == nil {
		t.Fatal("allowed returning to reservoir/AdamW after migrating")
	}
}

func TestCompactInstantRevision(t *testing.T) {
	const seed = 5551
	previous, next := ReferenceProduction(seed), CompactProduction(seed)
	if b := next.Recipe.Instant; b.Width != 96 || b.Blocks != 3 || b.FFN != 512 ||
		b.Steps != 750 || b.MinParameters != 461089 || b.MaxParameters != b.MinParameters {
		t.Fatalf("unexpected compact r budget: %+v", b)
	}
	onlyInstant := next
	onlyInstant.Version, onlyInstant.Recipe.Instant = previous.Version, previous.Recipe.Instant
	if onlyInstant != previous {
		t.Fatal("v6 changed more than r's architecture")
	}
	file := filepath.Join(t.TempDir(), "revision.json")
	raw := `{"Version":6,"ManualPi":true,"ReferenceFit":true,"MicroBatch":512,"LearningRate":0.001,"Recipe":{"Q":{"Steps":1000},"Instant":{"Width":96,"Blocks":3,"FFN":512,"MinParameters":461089,"MaxParameters":461089}}}`
	if err := os.WriteFile(file, []byte(raw), 0600); err != nil {
		t.Fatal(err)
	}
	for _, before := range []Plan{TunedProduction(seed), ManualProduction(seed), previous, next} {
		raw, err := proposedPlan(file, before)
		var got Plan
		if err != nil || json.Unmarshal(raw, &got) != nil || got != next {
			t.Fatalf("v%d→v6: expected the compact production plan, got %s (%v)", before.Version, raw, err)
		}
	}
	for _, alter := range []func(*Plan){
		func(p *Plan) { p.Version = 5 },
		func(p *Plan) { p.Recipe.Instant.Steps++ },
		func(p *Plan) { p.Recipe.Instant = previous.Recipe.Instant },
		func(p *Plan) { p.Recipe.R.Width = 96 },
	} {
		bad := next
		alter(&bad)
		if err := bad.validate(previous); err == nil {
			t.Fatalf("accepted invalid v6 migration: %+v", bad)
		}
	}
	rewind := previous
	rewind.Version = 7
	if err := rewind.validate(next); err == nil {
		t.Fatal("accepted restoring the old r architecture after v6")
	}
}

func TestExpandedPiRevision(t *testing.T) {
	before, after := CompactProduction(5551), ExpandedProduction(5551)
	file := filepath.Join(t.TempDir(), "revision.json")
	if err := os.WriteFile(file, []byte(`{"Version":7,"PartitionedPi":true,"Recipe":{"PiCapacity":10000000}}`), 0600); err != nil {
		t.Fatal(err)
	}
	raw, err := proposedPlan(file, before)
	var got Plan
	if err != nil || json.Unmarshal(raw, &got) != nil || got != after {
		t.Fatalf("bad v7 revision: %s (%v)", raw, err)
	}
	onlyPi := got
	onlyPi.Version, onlyPi.PartitionedPi, onlyPi.Recipe.PiCapacity = before.Version, false, before.Recipe.PiCapacity
	if onlyPi != before || got.bufferPiCapacity() != 1 {
		t.Fatal("v7 changed more than Π replay")
	}
	wrong := got
	wrong.Recipe.QCapacity++
	if err := wrong.validate(before); err == nil {
		t.Fatal("accepted a change to Q replay")
	}
	wrong = before
	wrong.Version = 8
	if err := wrong.validate(after); err == nil {
		t.Fatal("accepted discarding split Π replay")
	}
}

func TestLongInstantRevision(t *testing.T) {
	before, after := ExpandedProduction(5551), LongInstantProduction(5551)
	file := filepath.Join(t.TempDir(), "revision.json")
	if err := os.WriteFile(file, []byte(`{"Version":8,"Recipe":{"Instant":{"Steps":1500}}}`), 0600); err != nil {
		t.Fatal(err)
	}
	for _, previous := range []Plan{before, after} {
		raw, err := proposedPlan(file, previous)
		var got Plan
		if err != nil || json.Unmarshal(raw, &got) != nil || got != after {
			t.Fatalf("bad r budget revision: %s (%v)", raw, err)
		}
	}
	onlyInstant := after
	onlyInstant.Version, onlyInstant.Recipe.Instant.Steps = before.Version, before.Recipe.Instant.Steps
	if onlyInstant != before || after.Recipe.Instant.Steps != 2*after.Recipe.R.Steps {
		t.Fatal("v8 did not exclusively double r's budget")
	}
	for _, change := range []func(*Plan){
		func(p *Plan) { p.Recipe.Instant.Steps-- },
		func(p *Plan) { p.Recipe.R.Steps++ },
		func(p *Plan) { p.Recipe.Instant.Width += 32 },
	} {
		bad := after
		change(&bad)
		if bad.validate(before) == nil {
			t.Fatalf("accepted a different v8 change: %+v", bad)
		}
	}
}

func TestExtendedInstantRevision(t *testing.T) {
	before, after := LongInstantProduction(5551), ExtendedInstantProduction(5551)
	file := filepath.Join(t.TempDir(), "revision.json")
	if err := os.WriteFile(file, []byte(`{"Version":9,"Recipe":{"Instant":{"Steps":2000}}}`), 0600); err != nil {
		t.Fatal(err)
	}
	for _, previous := range []Plan{before, after} {
		raw, err := proposedPlan(file, previous)
		var got Plan
		if err != nil || json.Unmarshal(raw, &got) != nil || got != after {
			t.Fatalf("bad extended r budget revision: %s (%v)", raw, err)
		}
	}
	onlyInstant := after
	onlyInstant.Version, onlyInstant.Recipe.Instant.Steps = before.Version, before.Recipe.Instant.Steps
	if onlyInstant != before || before.Recipe.Instant.Steps != 1500 || after.Recipe.Instant.Steps != 2000 {
		t.Fatal("v9 must change only r from 1500 to 2000 steps")
	}
	wrong := after
	wrong.Recipe.Q.Steps++
	if wrong.validate(before) == nil || after.validate(ExpandedProduction(before.Seed)) == nil {
		t.Fatal("accepted an unapproved v9 change or skipped v8")
	}
}

func TestLargerAdvantageRevision(t *testing.T) {
	before, after := ExtendedInstantProduction(5551), LargerAdvantageProduction(5551)
	file := filepath.Join(t.TempDir(), "revision.json")
	if err := os.WriteFile(file, []byte(`{"Version":10,"Recipe":{"R":{"Steps":975},"Instant":{"Steps":4000}}}`), 0600); err != nil {
		t.Fatal(err)
	}
	for _, previous := range []Plan{before, after} {
		raw, err := proposedPlan(file, previous)
		var got Plan
		if err != nil || json.Unmarshal(raw, &got) != nil || got != after {
			t.Fatalf("bad R/r budget revision: %s (%v)", raw, err)
		}
	}
	onlyAdvantage := after
	onlyAdvantage.Version, onlyAdvantage.Recipe.R.Steps, onlyAdvantage.Recipe.Instant.Steps =
		before.Version, before.Recipe.R.Steps, before.Recipe.Instant.Steps
	if onlyAdvantage != before || after.Recipe.R.Steps*100 != before.Recipe.R.Steps*130 ||
		after.Recipe.Instant.Steps != 2*before.Recipe.Instant.Steps {
		t.Fatal("v10 must change only the R/r optimizer step budgets")
	}
	wrong := after
	wrong.Recipe.Pi.Steps++
	if wrong.validate(before) == nil || after.validate(LongInstantProduction(before.Seed)) == nil {
		t.Fatal("accepted an unapproved v10 change or skipped v9")
	}
}

func TestLongCriticRevision(t *testing.T) {
	before, after := LargerAdvantageProduction(5551), LongCriticProduction(5551)
	file := filepath.Join(t.TempDir(), "revision.json")
	rawRevision := `{"Version":11,"Recipe":{"R":{"Steps":975},"Instant":{"Steps":4000},"Q":{"Steps":1200}}}`
	if err := os.WriteFile(file, []byte(rawRevision), 0600); err != nil {
		t.Fatal(err)
	}
	for _, previous := range []Plan{ExtendedInstantProduction(5551), before, after} {
		raw, err := proposedPlan(file, previous)
		var got Plan
		if err != nil || json.Unmarshal(raw, &got) != nil || got != after {
			t.Fatalf("bad v%d→v11 critic revision: %s (%v)", previous.Version, raw, err)
		}
	}
	onlyCritic := after
	onlyCritic.Version, onlyCritic.Recipe.Q.Steps = before.Version, before.Recipe.Q.Steps
	if onlyCritic != before || after.Recipe.Q.Steps*100 != before.Recipe.Q.Steps*120 ||
		after.Recipe.Q.Steps/qTargetPeriod != 24 {
		t.Fatal("v11 must change only the Q step budget and keep the target refresh period")
	}
	wrong := after
	wrong.Recipe.QCapacity++
	if wrong.validate(before) == nil || after.validate(LongInstantProduction(before.Seed)) == nil {
		t.Fatal("accepted an unapproved v11 change or skipped v9")
	}
}

func TestScaledTrainingRevision(t *testing.T) {
	before, after := LongCriticProduction(5551), ScaledTrainingProduction(5551)
	file := filepath.Join(t.TempDir(), "revision.json")
	rawRevision := `{"Version":12,"Recipe":{"R":{"Steps":1268},"Instant":{"Steps":5200},"Q":{"Steps":1560}}}`
	if err := os.WriteFile(file, []byte(rawRevision), 0600); err != nil {
		t.Fatal(err)
	}
	for _, previous := range []Plan{before, after} {
		raw, err := proposedPlan(file, previous)
		var got Plan
		if err != nil || json.Unmarshal(raw, &got) != nil || got != after {
			t.Fatalf("bad v%d→v12 revision: %s (%v)", previous.Version, raw, err)
		}
	}
	onlySteps := after
	onlySteps.Version = before.Version
	onlySteps.Recipe.R.Steps, onlySteps.Recipe.Instant.Steps, onlySteps.Recipe.Q.Steps =
		before.Recipe.R.Steps, before.Recipe.Instant.Steps, before.Recipe.Q.Steps
	if onlySteps != before || after.Recipe.R.Steps != 1268 || after.Recipe.Instant.Steps != 5200 ||
		after.Recipe.Q.Steps != 1560 || after.Recipe.Q.Steps/qTargetPeriod != 31 {
		t.Fatal("v12 must scale only the three training step budgets")
	}
	wrong := after
	wrong.Recipe.Pi.Steps++
	if wrong.validate(before) == nil || after.validate(LargerAdvantageProduction(before.Seed)) == nil {
		t.Fatal("accepted an unapproved v12 change or skipped v11")
	}
}
