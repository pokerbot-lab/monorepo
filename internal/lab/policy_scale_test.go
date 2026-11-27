package lab

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"testing"

	"pokerlab/internal/cfr"
)

func TestPolicyScaleArchitectureMatchesExpectedSizes(t *testing.T) {
	if a := policyArchitecture(128, 3); a.Parameters != 663302 || a.Heads != 4 {
		t.Fatalf("unexpected reference architecture: %+v", a)
	}
	if a := policyArchitecture(256, 5); a.Parameters != 4184070 || a.Heads != 8 {
		t.Fatalf("unexpected target architecture: %+v", a)
	}
}

func TestStageScaleCopyPublishesOnlyVerifiedBytesWithoutOverwrite(t *testing.T) {
	d := t.TempDir()
	p := filepath.Join(d, "input")
	writer := func(s string) func(io.Writer) error {
		return func(w io.Writer) error {
			_, err := io.WriteString(w, s)
			return err
		}
	}
	hash := func(s string) string {
		x := sha256.Sum256([]byte(s))
		return hex.EncodeToString(x[:])
	}
	if err := stageScaleCopy(t.Context(), p, writer("wrong"), hash("right"), 5); err == nil {
		t.Fatal("published a wrong input digest")
	}
	if _, err := os.Stat(p); !os.IsNotExist(err) {
		t.Fatalf("failed check created an input: %v", err)
	}
	if err := stageScaleCopy(t.Context(), p, writer("right"), hash("right"), 5); err != nil {
		t.Fatal(err)
	}
	if err := stageScaleCopy(t.Context(), p, writer("other"), hash("other"), 5); err == nil {
		t.Fatal("overwrote a published input")
	}
	data, err := os.ReadFile(p)
	if err != nil || string(data) != "right" {
		t.Fatalf("wrong copied data: %s %v", data, err)
	}
	entries, err := os.ReadDir(d)
	if err != nil || len(entries) != 1 {
		t.Fatalf("orphaned stage file: %v %v", entries, err)
	}
}

func TestPolicyProbeRowsPreserveDeclaredShardOrderAndLimit(t *testing.T) {
	d := t.TempDir()
	var paths []string
	index := 0
	for shard, n := range []int{17, 300, 400} {
		path := filepath.Join(d, fmt.Sprintf("test-%d.parquet", shard))
		err := cfr.WriteShard(t.Context(), path, &cfr.DatasetBudget{}, func(emit func(cfr.Example) error) error {
			for range n {
				if err := emit(cfr.Example{Observation: []byte(fmt.Sprintf("observation-%d", index)), Target: []float32{1}, Iteration: 1}); err != nil {
					return err
				}
				index++
			}
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
		paths = append(paths, path)
	}
	obs, err := policyProbeRows(paths, 512)
	if err != nil || len(obs) != 512 {
		t.Fatalf("expected the first 512 rows, got %d: %v", len(obs), err)
	}
	for i, x := range obs {
		if string(x) != fmt.Sprintf("observation-%d", i) {
			t.Fatalf("row %d was overwritten or reordered: %s", i, x)
		}
	}
}
