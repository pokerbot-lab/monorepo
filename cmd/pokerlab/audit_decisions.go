package main

import (
	"context"
	"encoding/json"
	"flag"
	"os"
	"time"

	"pokerlab/internal/lab"
)

func auditDecisions(ctx context.Context, args []string) error {
	var opt lab.DecisionAuditOptions
	f := flag.NewFlagSet("audit-decisions", flag.ExitOnError)
	f.StringVar(&opt.Run, "run", "", "candidate committed run ID")
	f.IntVar(&opt.Generation, "generation", 0, "candidate committed generation")
	f.StringVar(&opt.Baseline, "baseline-run", "", "optional baseline run ID")
	f.IntVar(&opt.BaselineGen, "baseline-generation", 0, "baseline committed generation")
	f.StringVar(&opt.Python, "python", ".venv/bin/python", "Python executable for the independent CPU worker")
	f.IntVar(&opt.Blocks, "blocks", lab.DecisionAuditBlocks, "paired reference seed blocks per fixture")
	f.Uint64Var(&opt.Seed, "seed", lab.DecisionAuditSeed, "fixture reference seed")
	timeout := f.Duration("timeout", 20*time.Minute, "audit deadline")
	_ = f.Parse(args)
	ctx, cancel := context.WithTimeout(ctx, *timeout)
	defer cancel()
	report, err := lab.AuditDecisions(ctx, opt)
	if err != nil {
		return err
	}
	e := json.NewEncoder(os.Stdout)
	e.SetIndent("", "  ")
	return e.Encode(report)
}
