package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strconv"
	"strings"

	"pokerlab/internal/lab"
)

func benchPrefixBank(ctx context.Context, args []string) error {
	var o lab.PrefixBankBenchOptions
	f := flag.NewFlagSet("bench-prefix-bank", flag.ExitOnError)
	f.StringVar(&o.Run, "run", "", "source run ID (read only)")
	f.IntVar(&o.Generation, "generation", 0, "committed generation to pin")
	f.IntVar(&o.Roots, "roots", lab.PrefixBankRoots, "natural prefixes per line in each case")
	workers := f.String("workers", "128,512,2048,8192", "comma-separated prefix concurrency cases")
	f.Uint64Var(&o.Seed, "seed", 14883278879397072296, "same root seed for all cases")
	f.StringVar(&o.Python, "python", ".venv/bin/python", "PyTorch worker interpreter")
	f.StringVar(&o.Device, "device", "auto", "PyTorch device: auto, cpu or cuda")
	_ = f.Parse(args)
	if f.NArg() != 0 {
		return fmt.Errorf("unexpected positional argument: %s", f.Arg(0))
	}
	for _, s := range strings.Split(*workers, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(s))
		if err != nil {
			return fmt.Errorf("invalid prefix concurrency %q", s)
		}
		o.Workers = append(o.Workers, n)
	}
	out, err := lab.BenchPrefixBank(ctx, o)
	if err != nil {
		return err
	}
	e := json.NewEncoder(os.Stdout)
	e.SetIndent("", "  ")
	return e.Encode(out)
}
