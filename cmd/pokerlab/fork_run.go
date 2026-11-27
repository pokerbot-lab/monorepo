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

func forkRun(ctx context.Context, args []string) error {
	f := flag.NewFlagSet("fork-run", flag.ExitOnError)
	var o lab.ForkOptions
	f.StringVar(&o.Source, "source", "", "completed PostgreSQL/MinIO run ID")
	f.IntVar(&o.Through, "through", 0, "last frozen generation; must precede the final source generation")
	f.IntVar(&o.ExtendTo, "extend-to", 0, "carry a whole completed rollout run forward to this generation, preserving its training recipe")
	f.StringVar(&o.Directory, "out", "runs", "parent directory of the fork")
	f.Float64Var(&o.TrainingOpponentShare, "training-opponent-share", 0, "scripted share after the frozen prefix")
	f.Int64Var(&o.AdvantageReplayCap, "advantage-current-replay-cap", 0, "max current-generation rows before Advantage reservoir sampling; zero disables")
	timeout := f.Duration("timeout", 2*time.Minute, "prefix copy deadline")
	_ = f.Parse(args)
	if f.NArg() > 0 || *timeout <= 0 {
		return fmt.Errorf("unexpected arguments or invalid timeout")
	}
	ctx, cancel := context.WithTimeout(ctx, *timeout)
	defer cancel()
	r, err := lab.ForkRun(ctx, o)
	if err != nil {
		return err
	}
	return json.NewEncoder(os.Stdout).Encode(r)
}
