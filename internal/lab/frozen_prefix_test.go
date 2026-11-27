package lab

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"pokerlab/internal/ledger"
	"pokerlab/internal/wire"
)

func TestFrozenPrefixRebasesOnlyCommittedGenerationArtifacts(t *testing.T) {
	const source = "s3://pokerlab/runs/run-100/artifacts/"
	const target = "s3://pokerlab/runs/run-101/artifacts/"
	nameOf := func(ref string) string {
		if name, ok := strings.CutPrefix(ref, source); ok {
			return name
		}
		return ""
	}
	ref := func(name string) string { return target + name }
	adv := &wire.Model{Id: "adv", Head: "advantage", Path: source + "adv.pt"}
	policy := &wire.Model{Id: "avg", Head: "policy", Path: source + "avg.pt"}
	g := Generation{Iteration: 1, Advantage: &wire.Trained{Model: adv}, Policy: &wire.Trained{Model: policy},
		RegretShards:   []string{source + "regret-b.parquet", source + "regret-a.parquet"},
		StrategyShards: []string{source + "strategy.parquet"},
		League:         &LeagueReport{After: []LeagueMember{{Iteration: 1, Model: policy}}},
	}
	known := map[string]ledger.Artifact{
		"adv.pt":           {Name: "adv.pt", Digest: "adv", Bytes: 100},
		"avg.pt":           {Name: "avg.pt", Digest: "avg", Bytes: 101},
		"regret-b.parquet": {Name: "regret-b.parquet", Digest: "b", Bytes: 30},
		"regret-a.parquet": {Name: "regret-a.parquet", Digest: "a", Bytes: 40},
		"strategy.parquet": {Name: "strategy.parquet", Digest: "strategy", Bytes: 40},
		"later.pt":         {Name: "later.pt", Digest: "later", Bytes: 40},
	}
	data, err := json.Marshal(g)
	if err != nil {
		t.Fatal(err)
	}
	records := [][]byte{data}
	out, selected, err := rewriteFrozenPrefix(records, known, nameOf, ref)
	if err != nil || len(out) != 1 || len(selected) != 5 || selected["later.pt"].Name != "" {
		t.Fatalf("incorrect prefix set: %+v, %v", selected, err)
	}
	var got Generation
	if err := json.Unmarshal(out[0], &got); err != nil {
		t.Fatal(err)
	}
	if got.Advantage.GetModel().GetId() != adv.Id || got.Advantage.GetModel().GetPath() != ref("adv.pt") ||
		got.Policy.GetModel().GetPath() != ref("avg.pt") || got.League.After[0].Model.GetPath() != ref("avg.pt") ||
		!reflect.DeepEqual(got.RegretShards, []string{ref("regret-b.parquet"), ref("regret-a.parquet")}) ||
		string(records[0]) == string(out[0]) || strings.Contains(string(records[0]), target) {
		t.Fatalf("prefix lost original model identity, output order or provenance: %s", out[0])
	}
	bad := []ledger.Artifact{known["avg.pt"]}
	bad[0].Digest = "different"
	if frozenPrefixDigest(records, bad) == frozenPrefixDigest(records, []ledger.Artifact{known["avg.pt"]}) {
		t.Fatal("prefix receipt ignored artifact hash")
	}
	known["avg.pt"] = bad[0]
	if _, _, err := rewriteFrozenPrefix(records, known, nameOf, ref); err == nil {
		t.Fatal("accepted a wrong committed checkpoint digest")
	}
}

func TestExtendCarriesTheEntireRunWithoutChangingTrainingRecipe(t *testing.T) {
	o := Options{Iterations: 8, Seed: 314159, TrainBatch: 64, PolicyWidth: 256, PolicyBlocks: 5,
		TeacherGateSeeds: 1024, TeacherGatePrior: true, LeagueSize: 2}
	want := o
	want.Iterations = 16
	n, err := forkTrainingPlan(&o, ForkOptions{ExtendTo: 16})
	if err != nil || n != 8 || !reflect.DeepEqual(o, want) {
		t.Fatalf("incorrect extension: prefix=%d options=%+v err=%v", n, o, err)
	}
	for _, bad := range []ForkOptions{
		{ExtendTo: 16}, {ExtendTo: 32, Through: 8}, {ExtendTo: 32, TrainingOpponentShare: 0.1},
		{ExtendTo: 32, AdvantageReplayCap: 10}, {ExtendTo: 65},
	} {
		if _, err := forkTrainingPlan(&o, bad); err == nil || !reflect.DeepEqual(o, want) {
			t.Fatalf("allowed an ambiguous/budget-changing extension: %+v", bad)
		}
	}
	o.BatchProfileRoots = 16
	if _, err := forkTrainingPlan(&o, ForkOptions{ExtendTo: 32}); err == nil {
		t.Fatal("accepted a final-only batch profile in an intermediate generation")
	}
}

func TestExtendedWorkerKeepsTeachersResidentWithoutChangingExistingDefault(t *testing.T) {
	o := Options{Width: 128, Blocks: 3, PolicyWidth: 256, PolicyBlocks: 5, LeagueSize: 2, Iterations: 32}
	if o.localWorkerResident() != 4 {
		t.Fatal("changed default on normal runs")
	}
	o.FrozenPrefix = &FrozenPrefix{Extension: true}
	if n := o.localWorkerResident(); n != 36 {
		t.Fatalf("the measured architecture fits all teachers plus Policy slots: %d", n)
	}
	o.Width, o.Blocks = 384, 8
	if n := o.localWorkerResident(); n <= 4 || n >= 36 {
		t.Fatalf("large teachers did not respect the automatic weight budget: %d", n)
	}
	o.LocalWorkerResident = 16
	if o.localWorkerResident() != 16 {
		t.Fatal("explicit runtime-only cache capacity was ignored")
	}
}
