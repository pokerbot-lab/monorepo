package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strconv"
	"strings"
	"time"

	"pokerlab/internal/lab"
)

func benchRegret(ctx context.Context, args []string) error {
	f := flag.NewFlagSet("bench-regret", flag.ExitOnError)
	var o lab.RegretBenchOptions
	traversalBenchFlags(f, &o, 64, 8)
	f.IntVar(&o.RootWorkers, "traverse-root-workers", 8, "simultaneous roots per shard")
	f.BoolVar(&o.ComparePriority, "compare-batch-priority", false, "run each case with and without priority for ready large batches")
	f.BoolVar(&o.CompareAffinity, "compare-model-affinity", false, "compare interleaved and checkpoint-affine shard admission on one fixed layout")
	cases := f.String("rollout-cases", "0,64", "comma-separated extra rollout slots per shard for each case")
	_ = f.Parse(args)
	if f.NArg() != 0 {
		return fmt.Errorf("unexpected positional argument: %s", f.Arg(0))
	}
	for item := range strings.SplitSeq(*cases, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(item))
		if err != nil {
			return fmt.Errorf("invalid --rollout-cases entry %q", item)
		}
		o.RolloutCases = append(o.RolloutCases, n)
	}
	report, err := lab.BenchRegrets(ctx, o)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(report); err != nil {
		return err
	}
	expected := len(o.RolloutCases)
	if o.ComparePriority || o.CompareAffinity {
		expected *= 2
	}
	if len(report.Cases) != expected {
		return fmt.Errorf("benchmark cancelled before all cases ran: %w", ctx.Err())
	}
	for _, c := range report.Cases {
		if !c.Complete {
			return fmt.Errorf("one or more benchmark cases did not complete; see the JSON report")
		}
	}
	return nil
}

func traversalBenchFlags(f *flag.FlagSet, o *lab.RegretBenchOptions, roots, shardSize int) {
	f.StringVar(&o.Manifest, "manifest", "", "completed source run's manifest.json")
	f.IntVar(&o.Generation, "generation", 0, "published generation to freeze; 0 selects the last")
	f.StringVar(&o.Python, "python", ".venv/bin/python", "Python interpreter for the local worker")
	f.StringVar(&o.Device, "device", "auto", "PyTorch device: auto, cpu or cuda")
	f.Uint64Var(&o.Seed, "seed", 42, "fixed benchmark seed")
	f.IntVar(&o.Roots, "roots", roots, "tournament roots per case")
	f.IntVar(&o.Shards, "workers", 8, "simultaneous shard streams")
	f.IntVar(&o.ShardSize, "shard-size", shardSize, "roots in one shard")
	f.IntVar(&o.BatchSize, "inference-batch", 2048, "maximum physical inference batch")
	f.DurationVar(&o.BatchWait, "batch-wait", time.Millisecond, "batch collection window")
	f.IntVar(&o.CacheMiB, "cache-mib", 256, "independent inference cache per case; zero disables")
	f.IntVar(&o.DatasetMiB, "dataset-mib", 256, "total temporary Parquet budget for this benchmark")
	f.DurationVar(&o.CaseTimeout, "case-timeout", 2*time.Minute, "separate deadline for each case")
}

func benchStrategy(ctx context.Context, args []string) error {
	f := flag.NewFlagSet("bench-strategy", flag.ExitOnError)
	var o lab.StrategyBenchOptions
	traversalBenchFlags(f, &o.RegretBenchOptions, 8192, 512)
	cases := f.String("root-cases", "128,256,384,512", "comma-separated simultaneous roots per shard")
	_ = f.Parse(args)
	if f.NArg() != 0 {
		return fmt.Errorf("unexpected positional argument: %s", f.Arg(0))
	}
	for item := range strings.SplitSeq(*cases, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(item))
		if err != nil {
			return fmt.Errorf("invalid --root-cases entry %q", item)
		}
		o.RootCases = append(o.RootCases, n)
	}
	report, err := lab.BenchStrategy(ctx, o)
	if report != nil {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		if e := enc.Encode(report); e != nil {
			return e
		}
	}
	if err != nil {
		return err
	}
	for _, c := range report.Cases {
		if !c.Complete {
			return fmt.Errorf("one or more Strategy cases did not complete; see the JSON report")
		}
	}
	return nil
}
