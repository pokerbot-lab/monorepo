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

func auditSearch(ctx context.Context, args []string) error {
	f := flag.NewFlagSet("audit-search", flag.ExitOnError)
	var o lab.SearchAuditOptions
	f.StringVar(&o.Manifest, "manifest", "", "completed source run's manifest.json")
	f.IntVar(&o.Generation, "generation", 0, "generation with frozen Policy; 0 selects the last")
	f.StringVar(&o.Python, "python", ".venv/bin/python", "local Python worker")
	f.StringVar(&o.Device, "device", "auto", "PyTorch device")
	f.StringVar(&o.Lineup, "lineup", "tight", "sandbox opponents: random, pressure, tight, mirror-hu or mirror-3max")
	f.StringVar(&o.Street, "street", "turn", "preflop, flop, turn or river")
	f.StringVar(&o.Leaf, "leaf", "tournament", "tournament: continue to win/elimination; chips: settle the current hand only")
	f.IntVar(&o.ForecastRoots, "forecast-roots", 64, "organic starts for independent action-probability labels; 0 disables")
	f.IntVar(&o.Blocks, "blocks", 64, "paired blocks for Policy+Search vs Policy; 0 disables")
	f.IntVar(&o.MaxHands, "max-hands", 1, "try once on the selected street per hero hand, only within these opening hands")
	f.IntVar(&o.Worlds, "worlds", 32, "paired sampled worlds per legal root action")
	f.IntVar(&o.Workers, "workers", 4, "simultaneous arena roots")
	f.IntVar(&o.SearchWorkers, "search-workers", 32, "max concurrent inference rows / branches within a resolve")
	f.IntVar(&o.MaxLikelihood, "max-likelihood-rows", 16000, "budget for public-prefix likelihood inference")
	f.IntVar(&o.MaxDecisions, "max-decisions", 128, "continuation decision cap per sampled branch")
	f.DurationVar(&o.DecisionTimeout, "decision-timeout", 0, "optional search deadline, excluding the base Policy call")
	f.Float64Var(&o.Blend, "blend", .5, "weight on the root recommendation when it passes the paired screen")
	f.Uint64Var(&o.Seed, "seed", 19739, "independent audit seed")
	f.Func("hypothesis-manifest", "repeat exactly twice for a consensus check with independent frozen Policies; requires --forecast-roots 0", func(path string) error {
		if path == "" || len(o.Hypotheses) == 2 {
			return fmt.Errorf("provide exactly two nonempty hypothesis manifests")
		}
		o.Hypotheses = append(o.Hypotheses, path)
		return nil
	})
	timeout := f.Duration("timeout", 10*time.Minute, "overall sandbox audit deadline")
	_ = f.Parse(args)
	if f.NArg() > 0 || *timeout <= 0 {
		return fmt.Errorf("unexpected arguments or invalid timeout")
	}
	ctx, cancel := context.WithTimeout(ctx, *timeout)
	defer cancel()
	out, err := lab.AuditSearch(ctx, o)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(out)
}
