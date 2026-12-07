// Copy the committed feature-era Pi reservoir to an immutable local directory.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"

	"github.com/jackc/pgx/v5"
	"pokerlab/internal/ledger"
	"pokerlab/internal/objectstore"
	"pokerlab/internal/vr"
	"pokerlab/internal/vrrun"
)

func snapshot(ctx context.Context, run string, iteration int, out string, describe bool) error {
	dsn := os.Getenv("POKERLAB_POSTGRES_DSN")
	if dsn == "" || iteration < 1 || run == "" || (!describe && out == "") {
		return fmt.Errorf("need DSN, run, positive iteration and -out (or -describe)")
	}
	// Shared counterpart of ledger.Store.LockVRReplay. Never acquire the trainer's
	// ownership lock or initialize its schema. Disconnect releases the lock on errors.
	conn, err := pgx.Connect(ctx, dsn)
	if err != nil {
		return fmt.Errorf("cannot connect to ledger")
	}
	defer conn.Close(context.Background())
	if _, err = conn.Exec(ctx, "SELECT pg_advisory_lock_shared(hashtextextended($1::text,0))", "pokerlab/vr-replay/"+run); err != nil {
		return err
	}
	row, body, err := ledger.ReadGeneration(ctx, dsn, run, vr.Protocol, iteration)
	if err != nil {
		return fmt.Errorf("read committed %s I%d: %w", run, iteration, err)
	}
	var g vrrun.Generation
	if err = json.Unmarshal(body, &g); err != nil {
		return err
	}
	p, h := g.PiReplay, g.Config.Recipe.Pi
	if g.Iteration != iteration || !g.Config.ManualPi || p == nil || p.FeatureEpoch <= 0 || p.FeatureEpoch > iteration ||
		p.HistorySeen != 0 || len(p.Parts) == 0 || g.PiSeen <= p.LifetimeAtReset || h.Steps != 5000 ||
		g.Config.PiBatch != 2048 || g.Config.Recipe.Gamma != 2 || g.Config.League.Offset <= 0 {
		return fmt.Errorf("not a feature-era single-epoch league Pi reservoir")
	}
	parts := make([]map[string]any, 0, len(p.Parts))
	var size int64
	for i, a := range p.Parts {
		parts = append(parts, map[string]any{"path": fmt.Sprintf("part-%04d.parquet", i), "sha256": a.Digest, "bytes": a.Bytes, "source": a.Name})
		size += a.Bytes
	}
	m := map[string]any{"format": "vr-pi-corpus-v1", "run": run, "iteration": iteration, "plan_sha256": g.PlanSHA, "rules": json.RawMessage(row.Rules),
		"feature_epoch": p.FeatureEpoch, "epoch_seen": g.PiSeen - p.LifetimeAtReset, "capacity": g.Config.Recipe.PiCapacity,
		"offset": g.Config.League.Offset, "gamma": g.Config.Recipe.Gamma, "steps": h.Steps, "batch": g.Config.PiBatch, "seed": g.Config.Seed, "validation_slots": 200000,
		"head": map[string]any{"width": h.Width, "blocks": h.Blocks, "ffn": h.FFN, "min_parameters": h.MinParameters, "max_parameters": h.MaxParameters, "hand_features": true}, "parts": parts}
	if describe {
		fmt.Printf("%s I%d: epoch I%d, %d parts, %d bytes, %d steps for pooled Pi\n", run, iteration, p.FeatureEpoch, len(parts), size, h.Steps)
		return nil
	}
	if _, err := os.Lstat(out); !os.IsNotExist(err) {
		return fmt.Errorf("output must be a new directory: %s", out)
	}
	parent := filepath.Dir(out)
	if err = os.MkdirAll(parent, 0700); err != nil {
		return err
	}
	tmp, err := os.MkdirTemp(parent, ".pi-snapshot-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	store, err := objectstore.Open(ctx, run, objectstore.Bucket(), false)
	if err != nil {
		return err
	}
	for i, a := range p.Parts {
		f, err := os.OpenFile(filepath.Join(tmp, fmt.Sprintf("part-%04d.parquet", i)), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
		if err != nil {
			return err
		}
		err = store.StreamVerified(ctx, a, f)
		closeErr := f.Close()
		if err != nil {
			return err
		}
		if closeErr != nil {
			return closeErr
		}
	}
	data, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	if err = os.WriteFile(filepath.Join(tmp, "manifest.json"), data, 0600); err != nil {
		return err
	}
	return os.Rename(tmp, out)
}

func main() {
	run := flag.String("run", "vr-spin3x4-league-v17-20261204", "league run")
	it := flag.Int("iteration", 200, "exact committed local iteration")
	out := flag.String("out", "", "new local corpus directory")
	describe := flag.Bool("describe", false, "inspect metadata only; do not copy objects")
	flag.Parse()
	if err := snapshot(context.Background(), *run, *it, *out, *describe); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
