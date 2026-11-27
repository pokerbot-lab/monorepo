package ledger

import (
	"context"
	"fmt"
	"os"
	"testing"
	"time"
)

func TestPostgresSingleOwnerAndRecovery(t *testing.T) {
	dsn := os.Getenv("POKERLAB_TEST_POSTGRES_DSN")
	if dsn == "" {
		t.Skip("set POKERLAB_TEST_POSTGRES_DSN to test the job ledger against Postgres")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 25*time.Second)
	defer cancel()
	first, err := Open(ctx, dsn)
	if err != nil {
		t.Fatal(err)
	}
	defer first.Close()
	second, err := Open(ctx, dsn)
	if err != nil {
		t.Fatal(err)
	}
	defer second.Close()
	id := fmt.Sprintf("ledger-test-%d", time.Now().UnixNano())
	if err := first.Own(ctx, id); err != nil {
		t.Fatal(err)
	}
	if err := first.Create(ctx, Run{ID: id, Version: "test", Directory: "/test/only",
		Options: []byte(`{"roots":2}`), Rules: []byte(`{}`)}); err != nil {
		t.Fatal(err)
	}
	// Remove only rows inserted for this test, with a parameterized ID.
	defer func() {
		for _, sql := range []string{
			"DELETE FROM pokerlab_generations WHERE run_id=$1",
			"DELETE FROM pokerlab_tasks WHERE run_id=$1",
			"DELETE FROM pokerlab_runs WHERE id=$1",
		} {
			_, _ = second.conn.Exec(context.WithoutCancel(ctx), sql, id)
		}
	}()
	if err := second.Own(ctx, id); err == nil {
		t.Fatal("a second API took ownership of a live run")
	}
	ready, err := first.Begin(ctx, "shard-1", "traverse", "same")
	if err != nil || ready.Done || ready.Attempt != 1 {
		t.Fatalf("bad initial lease: %+v %v", ready, err)
	}
	a := Artifact{"one.parquet", "hash", 100}
	if err := first.Complete(ctx, ready, a, []byte(`{"roots":2}`)); err != nil {
		t.Fatal(err)
	}
	pending, err := first.Begin(ctx, "shard-2", "traverse", "same")
	if err != nil || pending.Attempt != 1 || pending.Done {
		t.Fatalf("bad interrupted lease: %+v %v", pending, err)
	}
	train, err := first.Begin(ctx, "advantage-2", "train", "plan")
	if err != nil {
		t.Fatal(err)
	}
	cp := TrainingCheckpoint{Attempt: 1, Step: 4, Artifact: Artifact{"optimizer.pt", "hash", 200}}
	if err := first.SaveTrainingCheckpoint(ctx, train, cp); err != nil {
		t.Fatal(err)
	}
	if err := first.SaveTrainingCheckpoint(ctx, train, cp); err == nil {
		t.Fatal("accepted a duplicate optimizer step")
	}
	if err := first.Publish(ctx, 2, []byte(`{}`)); err == nil {
		t.Fatal("invalid generation transition allowed")
	}
	if err := first.Publish(ctx, 1, []byte(`{"iteration":1}`)); err != nil {
		t.Fatal(err)
	}
	if err := first.Close(); err != nil {
		t.Fatal(err)
	}
	if err := second.Own(ctx, id); err != nil {
		t.Fatal(err)
	}
	state, err := second.Load(ctx)
	if err != nil || state.Iteration != 1 || state.State != "running" || state.CreatedAt.IsZero() {
		t.Fatalf("failed to restore generation cursor: %+v %v", state, err)
	}
	g, err := second.Generations(ctx)
	if err != nil || len(g) != 1 {
		t.Fatalf("failed to recover saved generation: %+v %v", g, err)
	}
	got, err := second.Begin(ctx, "shard-1", "traverse", "same")
	if err != nil || !got.Done || got.Artifact != a || got.Attempt != 1 {
		t.Fatalf("completed shard reran or lost its artifact: %+v %v", got, err)
	}
	if _, err := second.Begin(ctx, "shard-1", "traverse", "different"); err == nil {
		t.Fatal("task was reused with a different descriptor")
	}
	retried, err := second.Begin(ctx, "shard-2", "traverse", "same")
	if err != nil || retried.Done || retried.Attempt != 2 {
		t.Fatalf("did not retry the interrupted shard: %+v %v", retried, err)
	}
	if err := second.Complete(ctx, pending, a, []byte(`{}`)); err == nil {
		t.Fatal("a stale attempt completed a new lease")
	}
	resumed, err := second.Begin(ctx, train.Key, "train", "plan")
	if err != nil || resumed.Attempt != 2 || resumed.Checkpoint != cp {
		t.Fatalf("did not restore optimizer metadata: %+v %v", resumed, err)
	}
	later := cp
	later.Step = 8
	if err := second.SaveTrainingCheckpoint(ctx, train, later); err == nil {
		t.Fatal("stale lease advanced a training checkpoint")
	}
	later.Attempt = resumed.Attempt
	if err := second.SaveTrainingCheckpoint(ctx, resumed, later); err != nil {
		t.Fatal(err)
	}
	if err := second.Complete(ctx, resumed, Artifact{"final.pt", "weights", 50}, []byte(`{}`)); err != nil {
		t.Fatal(err)
	}
	done, err := second.Begin(ctx, train.Key, "train", "plan")
	if err != nil || !done.Done || done.Checkpoint != (TrainingCheckpoint{}) {
		t.Fatalf("optimizer state was not cleared when the model was committed: %+v %v", done, err)
	}
}

func TestForkPublishesOnlyCompletePrefixAtomically(t *testing.T) {
	dsn := os.Getenv("POKERLAB_TEST_POSTGRES_DSN")
	if dsn == "" {
		t.Skip("set POKERLAB_TEST_POSTGRES_DSN to test atomic fork publication")
	}
	ctx, cancel := context.WithTimeout(t.Context(), 15*time.Second)
	defer cancel()
	source, err := Open(ctx, dsn)
	if err != nil {
		t.Fatal(err)
	}
	defer source.Close()
	fork, err := Open(ctx, dsn)
	if err != nil {
		t.Fatal(err)
	}
	defer fork.Close()
	id := fmt.Sprintf("fork-test-%d", time.Now().UnixNano())
	dst := id + "-dst"
	defer func() {
		for _, table := range []string{"pokerlab_generations", "pokerlab_tasks", "pokerlab_runs"} {
			column := "run_id"
			if table == "pokerlab_runs" {
				column = "id"
			}
			_, _ = fork.conn.Exec(context.WithoutCancel(ctx), "DELETE FROM "+table+" WHERE "+column+" IN ($1,$2)", id, dst)
		}
	}()
	run := Run{ID: id, Version: "test", Directory: "/test", Options: []byte(`{}`), Rules: []byte(`{}`)}
	if err := source.Own(ctx, id); err != nil {
		t.Fatal(err)
	}
	if err := source.Create(ctx, run); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"prefix", "later"} {
		task, err := source.Begin(ctx, name, "train", name)
		if err != nil {
			t.Fatal(err)
		}
		if err := source.Complete(ctx, task, Artifact{name + ".pt", name, 10}, []byte(`{}`)); err != nil {
			t.Fatal(err)
		}
	}
	g := []byte(`{"iteration":1}`)
	if err := source.Publish(ctx, 1, g); err != nil {
		t.Fatal(err)
	}
	if err := fork.Own(ctx, dst); err != nil {
		t.Fatal(err)
	}
	run.ID = dst
	if err := fork.CreateFork(ctx, run, id, []string{"prefix.pt"}, [][]byte{g}); err == nil {
		t.Fatal("accepted an unfinished source")
	}
	if err := source.SetState(ctx, "complete", ""); err != nil {
		t.Fatal(err)
	}
	if err := fork.CreateFork(ctx, run, id, []string{"missing.pt"}, [][]byte{g}); err == nil {
		t.Fatal("accepted an uncommitted artifact")
	}
	if _, err := fork.Load(ctx); err == nil {
		t.Fatal("failed publication left a resumable run")
	}
	if err := fork.CreateFork(ctx, run, id, []string{"prefix.pt"}, [][]byte{g}); err != nil {
		t.Fatal(err)
	}
	state, err := fork.Load(ctx)
	if err != nil || state.Iteration != 1 || state.State != "running" {
		t.Fatalf("wrong branch cursor: %+v, %v", state, err)
	}
	artifacts, err := fork.Artifacts(ctx)
	if err != nil || len(artifacts) != 1 || artifacts[0].Name != "prefix.pt" {
		t.Fatalf("wrong artifact inheritance: %+v, %v", artifacts, err)
	}
	state, err = source.Load(ctx)
	if err != nil || state.State != "complete" || state.Iteration != 1 {
		t.Fatalf("source was modified: %+v, %v", state, err)
	}
}
