package main

import (
	"context"
	"flag"
	"fmt"

	"pokerlab/internal/lab"
)

func serveArchiveMonitor(ctx context.Context, args []string) error {
	f := flag.NewFlagSet("monitor", flag.ContinueOnError)
	var o lab.ArchiveMonitorOptions
	f.StringVar(&o.Manifest, "manifest", "", "saved run manifest (read-only)")
	f.StringVar(&o.HTTP, "http", "127.0.0.1:8788", "loopback monitoring listener")
	f.StringVar(&o.Follow, "follow", "", "loopback host:port of an active API to follow without restarting it")
	f.IntVar(&o.SampleRoots, "sample-roots", 0, "optional frozen matched-run diagnostics per line, no training")
	f.BoolVar(&o.DecisionAudits, "decision-audits", false, "audit committed Advantage checkpoints on CPU and save fixed-position reports")
	f.StringVar(&o.Python, "python", ".venv/bin/python", "local inference worker for frozen probes")
	f.StringVar(&o.Device, "device", "cpu", "inference device for frozen probes")
	if err := f.Parse(args); err != nil {
		return err
	}
	if f.NArg() != 0 || o.Manifest == "" {
		return fmt.Errorf("--manifest is required")
	}
	return lab.ServeArchiveMonitor(ctx, o)
}
