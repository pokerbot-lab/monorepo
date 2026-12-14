package lab

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
	"pokerlab/internal/wire"
)

func TestRegretBenchBatchPriorityPairsSameRolloutBudget(t *testing.T) {
	o := RegretBenchOptions{RolloutCases: []int{0, 384}, ComparePriority: true}
	want := []regretBenchVariant{{workers: 0}, {workers: 0, preferLarge: true},
		{workers: 384}, {workers: 384, preferLarge: true}}
	got := o.variants()
	if len(got) != len(want) {
		t.Fatalf("wrong number of benchmark cases: %v", got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("case %d: got %+v, want %+v", i, got[i], want[i])
		}
	}
}

func TestFrozenRegretWorkloadPinsRosterAndSeeds(t *testing.T) {
	g := Generation{Iteration: 2, Advantage: &wire.Trained{Model: &wire.Model{Id: "current", Head: "advantage"}},
		League: &LeagueReport{After: []LeagueMember{{Model: &wire.Model{Id: "parent", Head: "policy"}}}}}
	a, models, digest, err := frozenRegretPlan(g, 42, 64, 0)
	if err != nil || len(models) != 2 {
		t.Fatalf("bad frozen source: %v", err)
	}
	b, _, other, err := frozenRegretPlan(g, 42, 64, 0)
	if err != nil || other != digest {
		t.Fatalf("identical source did not have an identical plan: %v", err)
	}
	for i := range 64 {
		root := a.root(i)
		if root != b.root(i) || root.table[root.seat].Id != "current" {
			t.Fatalf("changed root %d", i)
		}
		for j := range poker.Seats {
			if j != root.seat && root.table[j].Id != "parent" {
				t.Fatalf("unexpected opponent at root %d", i)
			}
		}
	}
	_, _, other, err = frozenRegretPlan(g, 43, 64, 0)
	if err != nil || other == digest {
		t.Fatal("fingerprint ignored the seeds")
	}
}

func TestRegretBenchRefusesChangedCheckpoint(t *testing.T) {
	path := filepath.Join(t.TempDir(), "frozen.pt")
	if err := os.WriteFile(path, []byte("before"), 0600); err != nil {
		t.Fatal(err)
	}
	sha := sha256.Sum256([]byte("before"))
	model := &wire.Model{Id: hex.EncodeToString(sha[:]), Head: "policy", Path: path}
	if _, err := verifyBenchModels(t.Context(), manifest{}, []*wire.Model{model}); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("after!"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := verifyBenchModels(t.Context(), manifest{}, []*wire.Model{model}); err == nil {
		t.Fatal("same-size corruption accepted")
	}
}

func TestRegretFingerprintsDistinguishNumericalAndTrajectoryChanges(t *testing.T) {
	dir := t.TempDir()
	write := func(start byte, value float32) RegretBenchCase {
		t.Helper()
		path := filepath.Join(dir, fmt.Sprintf("%d-%v.parquet", start, value))
		err := cfr.WriteShard(t.Context(), path, &cfr.DatasetBudget{}, func(emit func(cfr.Example) error) error {
			for i := range 300 {
				if err := emit(cfr.Example{Observation: []byte{start, byte(i)}, Iteration: 1,
					Target: []float32{value, 0, 0, 0, 0, 0}}); err != nil {
					return err
				}
			}
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
		files := []string{path}
		fingerprint, err := fingerprintRegrets(t.Context(), files)
		if err != nil || fingerprint.Rows != 300 {
			t.Fatalf("incorrect row fingerprint: %+v %v", fingerprint, err)
		}
		return RegretBenchCase{Fingerprint: &fingerprint, files: files}
	}
	base, variant := write(1, 0), write(1, 0.25)
	comparison, err := compareRegrets(t.Context(), base, variant)
	if err != nil || !comparison.SameObservations || comparison.SameTargets ||
		comparison.MaxTargetDelta == nil || *comparison.MaxTargetDelta != 0.25 {
		t.Fatalf("did not distinguish numerical drift: %+v %v", comparison, err)
	}
	comparison, err = compareRegrets(t.Context(), base, write(2, 0.25))
	if err != nil || comparison.SameObservations || comparison.MaxTargetDelta != nil {
		t.Fatalf("compared targets on different trajectories: %+v %v", comparison, err)
	}
}
