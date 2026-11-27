package lab

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"pokerlab/internal/ledger"
)

func TestVerifyArtifactFailsClosedOnTampering(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	path := filepath.Join(dir, "regret-0001-00001-a0001.parquet")
	if err := os.WriteFile(path, []byte("original"), 0600); err != nil {
		t.Fatal(err)
	}
	a, err := inspectArtifact(ctx, path)
	if err != nil {
		t.Fatal(err)
	}
	if err := verifyArtifact(ctx, dir, a); err != nil {
		t.Fatalf("original artifact failed verification: %v", err)
	}
	if err := os.WriteFile(path, []byte("tampered"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := verifyArtifact(ctx, dir, a); err == nil {
		t.Fatal("same-size tampering was not detected")
	}
	if err := verifyArtifact(ctx, dir, ledger.Artifact{Name: "../outside"}); err == nil {
		t.Fatal("accepted artifact outside its run directory")
	}
}
