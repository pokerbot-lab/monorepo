package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"time"

	"pokerlab/internal/lab"
)

func auditFixedHoldout(ctx context.Context, args []string) error {
	var o lab.FixedHoldoutOptions
	f := flag.NewFlagSet("audit-cohort-holdout", flag.ExitOnError)
	f.StringVar(&o.Control, "control", "", "committed control run ID")
	f.BoolVar(&o.TeacherControl, "teacher-control", false, "compare each Policy to its own committed Advantage mixture instead of a separate run")
	f.StringVar(&o.Candidate, "candidate", "", "committed challenger run ID")
	f.IntVar(&o.Iteration, "iteration", 8, "committed candidate generation")
	f.IntVar(&o.ControlIteration, "control-iteration", 0, "committed control generation; defaults to --iteration")
	f.StringVar(&o.RivalManifest, "rival-manifest", "", "independently trained published rival run")
	f.IntVar(&o.RivalIteration, "rival-iteration", 2, "rival Policy iteration")
	f.StringVar(&o.RivalSHA, "rival-sha256", "", "full SHA-256 of the frozen rival")
	f.StringVar(&o.Directory, "out", "runs", "parent directory for new holdout receipts")
	f.StringVar(&o.Python, "python", ".venv/bin/python", "local audit worker Python")
	f.StringVar(&o.Device, "device", "cpu", "audit worker device")
	f.IntVar(&o.Blocks, "seeds", 1024, "shared independent seed blocks per lineup and lineage")
	f.IntVar(&o.Workers, "workers", 96, "concurrently simulated blocks, bounded globally")
	f.Uint64Var(&o.Seed, "seed", 0, "independent holdout seed (required)")
	timeout := f.Duration("timeout", 2*time.Hour, "global holdout time budget for this iteration")
	_ = f.Parse(args)
	if f.NArg() > 0 || *timeout <= 0 {
		return fmt.Errorf("unexpected arguments or invalid timeout")
	}
	ctx, cancel := context.WithTimeout(ctx, *timeout)
	defer cancel()
	r, err := lab.AuditFixedHoldout(ctx, o)
	if err != nil {
		return err
	}
	return json.NewEncoder(os.Stdout).Encode(r)
}
