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

func auditLeafValue(ctx context.Context, args []string) error {
	f := flag.NewFlagSet("audit-leaf-value", flag.ExitOnError)
	var o lab.LeafValueOptions
	f.StringVar(&o.Manifest, "manifest", "", "completed source run's manifest.json")
	f.IntVar(&o.Generation, "generation", 0, "generation with frozen Policy; 0 selects the last")
	f.StringVar(&o.Directory, "out", "runs", "parent directory for new local Value artifacts")
	f.StringVar(&o.Python, "python", ".venv/bin/python", "local Python worker")
	f.StringVar(&o.Device, "device", "auto", "PyTorch device")
	f.IntVar(&o.TrainRoots, "train-roots", 2048, "training first hands per start geometry")
	f.IntVar(&o.CalRoots, "calibration-roots", 512, "separate calibration first hands per start geometry")
	f.IntVar(&o.TestRoots, "test-roots", 512, "held-out first hands per geometry and opponent ensemble")
	f.IntVar(&o.ThreeMaxFactor, "mirror-three-max-factor", 1, "3-Max start multiplier in mirror splits; only keep extra three-player continuations")
	f.BoolVar(&o.CompareMixture, "compare-mixture", false, "compare self-play Value against a Value trained on a frozen mixture of profiles")
	f.Func("opponent-manifest", "repeat twice for independently trained opponents used only on the mixture holdout", func(path string) error {
		if path == "" || len(o.Opponents) == 2 {
			return fmt.Errorf("provide exactly two nonempty opponent manifests")
		}
		o.Opponents = append(o.Opponents, path)
		return nil
	})
	f.IntVar(&o.TrainReplays, "train-replays", 4, "independent continuations per training boundary")
	f.IntVar(&o.TestReplays, "test-replays", 12, "independent continuations per calibration or test boundary")
	f.IntVar(&o.Steps, "steps", 512, "Value AdamW updates with minibatch 64")
	f.IntVar(&o.Workers, "workers", 32, "parallel sandbox roots")
	f.Uint64Var(&o.Seed, "seed", 59221, "split seed, independent of the frozen Policy")
	timeout := f.Duration("timeout", 15*time.Minute, "overall leaf audit deadline")
	_ = f.Parse(args)
	if f.NArg() != 0 || *timeout <= 0 {
		return fmt.Errorf("unexpected arguments or invalid timeout")
	}
	ctx, cancel := context.WithTimeout(ctx, *timeout)
	defer cancel()
	r, err := lab.AuditLeafValue(ctx, o)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(r)
}
