package lab

import (
	"path/filepath"
	"testing"
)

func TestSupervisorNeverGuessesRunID(t *testing.T) {
	file := filepath.Join(t.TempDir(), "handoff.json")
	if _, err := readAPIReference(file, ""); err == nil {
		t.Fatal("supervisor guessed an ID before the API registered")
	}
	if got, err := readAPIReference(file, "run-123"); err != nil || got != "run-123" {
		t.Fatalf("lost explicit resume ID: %s %v", got, err)
	}
	for _, id := range []string{"../../run-123", "run-999", "run-123"} {
		if err := writeJSON(file, apiReference{ID: id}); err != nil {
			t.Fatal(err)
		}
		got, err := readAPIReference(file, "run-123")
		if id == "run-123" && (err != nil || got != id) || id != "run-123" && err == nil {
			t.Fatalf("incorrect ID accepted or rejected: %q %q %v", id, got, err)
		}
	}
}

func TestExternalWorkerNeedsFixedEndpointInSupervisedRun(t *testing.T) {
	path := filepath.Join(t.TempDir(), "handoff.json")
	t.Setenv(apiReferenceEnv, path)
	dir := filepath.Join(t.TempDir(), "run-123")
	if err := publishAPIReference(dir, Options{GRPC: "127.0.0.1:0"}, true); err == nil {
		t.Fatal("supervisor allowed an ephemeral gRPC address with an external worker")
	}
	if err := publishAPIReference(dir, Options{GRPC: "127.0.0.1:8001"}, false); err == nil {
		t.Fatal("supervisor accepted a run without a durable ledger")
	}
	if err := publishAPIReference(dir, Options{GRPC: "127.0.0.1:8001"}, true); err != nil {
		t.Fatal(err)
	}
	if got, err := readAPIReference(path, ""); err != nil || got != "run-123" {
		t.Fatalf("valid handoff failed: %s %v", got, err)
	}
}
