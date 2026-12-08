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

func auditTournamentLength(ctx context.Context, args []string) error {
	var o lab.TournamentLengthOptions
	f := flag.NewFlagSet("audit-cohort-length", flag.ExitOnError)
	f.StringVar(&o.Run, "run", "", "durable fixed cohort run ID")
	f.IntVar(&o.Iteration, "iteration", 8, "frozen committed iteration")
	f.IntVar(&o.Roots, "roots", 2048, "even number of matched tournaments per lineage and profile")
	f.IntVar(&o.Workers, "workers", 96, "maximum concurrent tournaments")
	f.Uint64Var(&o.Seed, "seed", 0, "independent audit seed (required)")
	f.StringVar(&o.Python, "python", ".venv/bin/python", "local inference worker interpreter")
	f.StringVar(&o.Device, "device", "cpu", "inference device")
	f.BoolVar(&o.MatchedHandCoverage, "matched-hand-coverage", false, "expand the new target schedule on frozen tables without fitting")
	timeout := f.Duration("timeout", 70*time.Minute, "read-only audit deadline")
	_ = f.Parse(args)
	if f.NArg() != 0 || *timeout <= 0 {
		return fmt.Errorf("unexpected arguments or invalid timeout")
	}
	ctx, cancel := context.WithTimeout(ctx, *timeout)
	defer cancel()
	r, err := lab.AuditTournamentLength(ctx, o)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(r)
}
