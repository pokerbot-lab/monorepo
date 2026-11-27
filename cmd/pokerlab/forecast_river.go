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

func forecastRiver(ctx context.Context, args []string) error {
	f := flag.NewFlagSet("forecast-river", flag.ExitOnError)
	var o lab.RiverForecastOptions
	f.StringVar(&o.Manifest, "manifest", "", "completed source run's manifest.json")
	f.IntVar(&o.Generation, "generation", 0, "generation with the frozen Policy; 0 selects the last")
	f.StringVar(&o.Python, "python", ".venv/bin/python", "local Python worker")
	f.StringVar(&o.Device, "device", "auto", "PyTorch device")
	f.StringVar(&o.Lineup, "lineup", "mirror", "offline label opponent: mirror, tight or pressure")
	f.IntVar(&o.Roots, "roots", 1024, "independent organic HU starts")
	f.IntVar(&o.MaxHands, "max-hands", 1, "collect the first qualifying river within this many hands")
	f.IntVar(&o.Replays, "replays", 24, "search continuations per nonterminal settlement")
	f.IntVar(&o.LabelReplays, "label-replays", 32, "independent label continuations per nonterminal action")
	f.IntVar(&o.Workers, "workers", 8, "simultaneous forecasts")
	f.Uint64Var(&o.Seed, "seed", 24371, "held-out sandbox seed")
	f.DurationVar(&o.DecisionTimeout, "decision-timeout", 0, "optional deadline per forecast; omit for deterministic budget-only evaluation")
	timeout := f.Duration("timeout", 8*time.Minute, "overall forecast audit deadline")
	_ = f.Parse(args)
	if f.NArg() != 0 || *timeout <= 0 {
		return fmt.Errorf("unexpected positional arguments or invalid timeout")
	}
	ctx, cancel := context.WithTimeout(ctx, *timeout)
	defer cancel()
	result, err := lab.AuditRiverForecast(ctx, o)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(result)
}
