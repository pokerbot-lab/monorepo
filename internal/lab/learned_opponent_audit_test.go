package lab

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/objectstore"
	"pokerlab/internal/wire"
)

func TestLearnedOpponentPinsFinalPolicyFromDistinctSource(t *testing.T) {
	dir := t.TempDir()
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	makeModel := func(name string) *wire.Model {
		t.Helper()
		payload := []byte(name)
		digest := sha256.Sum256(payload)
		path := filepath.Join(dir, name+".pt")
		if err := os.WriteFile(path, payload, 0600); err != nil {
			t.Fatal(err)
		}
		return &wire.Model{Id: hex.EncodeToString(digest[:]), Path: path, Head: "policy"}
	}
	old, a, b := makeModel("promoted"), makeModel("final-A"), makeModel("final-B")
	write := func(id string, seed uint64, final *wire.Model, r poker.Rules) string {
		t.Helper()
		path := filepath.Join(dir, id+".json")
		g := []Generation{{Iteration: 1, Policy: &wire.Trained{Model: old}, Promoted: true},
			{Iteration: 2, Policy: &wire.Trained{Model: final}}}
		m := manifest{Schema: poker.ObservationVersion, Options: Options{Seed: seed}, Rules: r,
			Status: Status{Run: id, Stage: "complete", History: g}}
		if err := writeJSON(path, m); err != nil {
			t.Fatal(err)
		}
		return path
	}
	source := manifest{Rules: rules, Status: Status{Run: "run-100"}, Options: Options{Seed: 42}}
	path1, path2 := write("run-200", 11, a, rules), write("run-201", 12, b, rules)
	out, err := loadLearnedOpponents(t.Context(), source, []string{path1, path2})
	if err != nil || len(out) != 2 || out[0].Checkpoint != a.Id || out[1].Checkpoint != b.Id ||
		out[0].Generation != 2 || out[1].TrainingSeed != 12 {
		t.Fatalf("did not preselect the final Policy: %+v %v", out, err)
	}
	externalControl := manifest{Rules: rules, Status: Status{Run: "run-300",
		History: []Generation{{Policy: &wire.Trained{Model: b}}}}, Options: Options{Seed: 42}}
	if _, err := loadLearnedOpponents(t.Context(), source, []string{path1, path2}, externalControl); err == nil ||
		!strings.Contains(err.Error(), "outside the source league") {
		t.Fatalf("accepted a model used by the external control: %v", err)
	}
	otherRules := rules
	otherRules.ActionSeconds++
	for _, tc := range []struct {
		path, reason string
	}{
		{path1, "independent run"},
		{write("run-202", 42, b, rules), "training seed"},
		{write("run-203", 11, b, rules), "training seed"},
		{write("run-204", 13, a, rules), "distinct final Policy"},
		{write("run-205", 14, b, otherRules), "different tournament rules"},
	} {
		_, err := loadLearnedOpponents(t.Context(), source, []string{path1, tc.path})
		if err == nil || !strings.Contains(err.Error(), tc.reason) {
			t.Fatalf("%s: wanted %q, got %v", tc.path, tc.reason, err)
		}
	}
	mixed := source
	mixed.Options.ArtifactBucket = "pokerlab"
	if _, err := loadLearnedOpponents(t.Context(), mixed, []string{path1, path2}); err == nil ||
		!strings.Contains(err.Error(), "same artifact transport") {
		t.Fatalf("mixed local and remote sources were accepted: %v", err)
	}
	source.Status.History = []Generation{{League: &LeagueReport{After: []LeagueMember{{Model: b}}}}}
	if _, err := loadLearnedOpponents(t.Context(), source, []string{path1, path2}); err == nil ||
		!strings.Contains(err.Error(), "outside the source league") {
		t.Fatalf("accepted model already used by the source league: %v", err)
	}
	source.Status.History = nil
	if err := os.WriteFile(b.Path, []byte("corrupt!"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := loadLearnedOpponents(t.Context(), source, []string{path1, path2}); err == nil ||
		!strings.Contains(err.Error(), "digest mismatch") {
		t.Fatalf("accepted changed checkpoint bytes: %v", err)
	}
}

func TestAuditControlAllowsSameGenerationFromFrozenSibling(t *testing.T) {
	dir := t.TempDir()
	payload := []byte("external checkpoint fixture")
	digest := sha256.Sum256(payload)
	model := &wire.Model{Id: hex.EncodeToString(digest[:]), Path: filepath.Join(dir, "control.pt"), Head: "policy"}
	if err := os.WriteFile(model.Path, payload, 0600); err != nil {
		t.Fatal(err)
	}
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	from := manifest{Rules: rules, Options: Options{Seed: 42}, Status: Status{Run: "run-11"}}
	to := manifest{Schema: poker.ObservationVersion, Rules: rules, Options: from.Options,
		Status: Status{Run: "run-12", Stage: "complete", History: []Generation{{Iteration: 1},
			{Iteration: 2, Policy: &wire.Trained{Model: model}}}}}
	path := filepath.Join(dir, "manifest.json")
	if err := writeJSON(path, to); err != nil {
		t.Fatal(err)
	}
	o := PolicyAuditOptions{Generation: 2, ControlManifest: path}
	got, err := resolveAuditControl(t.Context(), from, &o)
	if err != nil || got.model.GetId() != model.Id || o.Control != 2 || got.source == nil || got.source.Status.Run != "run-12" {
		t.Fatalf("could not select same generation from sibling: %+v %v", got, err)
	}
	from.Rules.ActionSeconds++
	if _, err := resolveAuditControl(t.Context(), from, &o); err == nil {
		t.Fatal("accepted a control with different rules")
	}
}

func TestLearnedPolicyAuditPairsUnmodifiedPolicies(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	a, b := &wire.Model{Id: "a", Head: "policy"}, &wire.Model{Id: "b", Head: "policy"}
	predict := neural.PredictFunc(func(_ context.Context, m *wire.Model, _ []byte) (neural.Vector, error) {
		if m.Id == "a" {
			return neural.Vector{.1, .7, .05, .05, .05, .05}, nil
		}
		return neural.Vector{.25, .25, .05, .05, .1, .3}, nil
	})
	student, control := cfr.Heuristic("tight"), cfr.Random
	rivals := []learnedOpponent{
		{LearnedOpponent: LearnedOpponent{TrainingSeed: 3, Checkpoint: a.Id}, model: a},
		{LearnedOpponent: LearnedOpponent{TrainingSeed: 5, Checkpoint: b.Id}, model: b},
	}
	const seed, blocks = 151, 24
	got, err := auditLearnedPolicies(t.Context(), rules, seed, blocks, 4, student, control, predict, rivals)
	if err != nil || len(got.Lineups) != 3 {
		t.Fatalf("missing learned lineups: %+v, %v", got, err)
	}
	for i, pair := range [][2]*wire.Model{{a, a}, {a, b}, {b, b}} {
		l := got.Lineups[i]
		lineup := cfr.Lineup{Name: l.Result.Lineup,
			Opponent: [2]cfr.Agent{cfr.Network(predict, pair[0]), cfr.Network(predict, pair[1])}}
		want, err := cfr.Evaluate(t.Context(), rules, poker.Seed(seed, 769, uint64(i)), blocks, 1,
			&cfr.Counters{}, student, control, lineup)
		if err != nil || l.Opponents != [2]string{pair[0].Id, pair[1].Id} || !reflect.DeepEqual(l.Result, want) {
			t.Fatalf("wrong learned pair %d: %+v vs %+v, %v", i, l, want, err)
		}
	}
}

func TestPolicyAuditCheckpointSourceDoesNotRouteUnknownPaths(t *testing.T) {
	hub := neural.NewHub()
	source, external := &objectstore.Store{}, &objectstore.Store{}
	model := &wire.Model{Path: "s3://pokerlab/runs/run-7/artifacts/policy-0001.pt"}
	if err := setPolicyAuditSources(hub, source, []*wire.Model{model}, nil); err != nil {
		t.Fatal(err)
	}
	unknown := &wire.Model{Path: "s3://pokerlab/runs/run-8/artifacts/policy-0001.pt"}
	if _, err := hub.Infer(t.Context(), unknown, nil); err == nil || !strings.Contains(err.Error(), "verified audit sources") {
		t.Fatalf("attempted inference of an unverified checkpoint: %v", err)
	}
	if err := setPolicyAuditSources(hub, source, []*wire.Model{model}, []learnedOpponent{{model: model, objects: external}}); err == nil {
		t.Fatal("ambiguous checkpoint route")
	}
}
