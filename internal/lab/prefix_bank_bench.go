package lab

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/traverse"
	"pokerlab/internal/wire"
)

type PrefixBankBenchOptions struct {
	Run        string `json:"run"`
	Generation int    `json:"source_generation"`
	Roots      int    `json:"prefixes_per_line"`
	Workers    []int  `json:"concurrency_cases"`
	Seed       uint64 `json:"seed"`
	Python     string `json:"python"`
	Device     string `json:"requested_device"`
}

type PrefixBankBenchReport struct {
	Protocol string                 `json:"protocol"`
	Options  PrefixBankBenchOptions `json:"options"`
	Roster   []string               `json:"frozen_advantage_sha256"`
	Device   string                 `json:"worker_device"`
	Cases    []PrefixBankBenchCase  `json:"cases"`
}

type PrefixBankBenchCase struct {
	Bank                       PrefixBankReport `json:"bank"`
	SelectionSHA               string           `json:"selection_sha256"`
	PrefixRowsPerSecond        float64          `json:"prefix_inference_rows_per_second"`
	LatePrecheckedPerMinuteHU3 [2]float64       `json:"late_11_plus_prechecked_starts_per_minute_hu_3max"`
}

// BenchPrefixBank reads a committed roster without creating a run or fitting
// anything. Each case starts with a new inference cache on the same worker.
func BenchPrefixBank(ctx context.Context, o PrefixBankBenchOptions) (PrefixBankBenchReport, error) {
	out := PrefixBankBenchReport{Protocol: "chip-ev-prefix-bank-throughput-v1", Options: o}
	if o.Python == "" || o.Generation < 1 || o.Roots < 1 || o.Roots > PrefixBankRoots ||
		len(o.Workers) == 0 || len(o.Workers) > 8 || o.Device != "auto" && o.Device != "cpu" && o.Device != "cuda" {
		return out, fmt.Errorf("invalid prefix bank benchmark")
	}
	seen := make(map[int]bool)
	for _, n := range o.Workers {
		if n < 1 || n > traverse.MaxActiveRoots || n > o.Roots*5 || seen[n] {
			return out, fmt.Errorf("benchmark concurrency must be unique and at most min(%d, prefixes across five lines)", traverse.MaxActiveRoots)
		}
		seen[n] = true
	}
	setup, err := loadFixedPrefix(ctx, o.Run, o.Generation)
	if err != nil {
		return out, err
	}
	if setup.options.MatchedHandLeaf != cfr.MatchedChip || setup.options.PopulationSize != 5 ||
		!setup.options.ExactBlindClock || !setup.options.StableAdvantageInference {
		return out, fmt.Errorf("benchmark requires five frozen Chip EV Advantage checkpoints")
	}
	cp := setup.history[len(setup.history)-1].Population.Candidates
	roster := make([]*wire.Model, len(cp))
	for i, c := range cp {
		roster[i] = c.Member.Advantage.GetModel()
		out.Roster = append(out.Roster, roster[i].GetId())
	}
	err = cfr.Parallel(ctx, len(roster), 4, func(ctx context.Context, i int) error {
		m := roster[i]
		return setup.objects.RegisterCheckpoint(ctx, m.GetPath(), m.GetId())
	})
	if err != nil {
		return out, err
	}
	hub := neural.NewHub()
	hub.SetCheckpointSource(setup.objects.Download)
	device, stop, err := startAuditWorker(ctx, hub, o.Python, o.Device, len(roster))
	if err != nil {
		return out, err
	}
	defer stop()
	out.Device = device
	obs, err := cfr.Observation(poker.New(setup.rules, o.Seed))
	if err != nil {
		return out, err
	}
	for _, m := range roster {
		if _, err := hub.Infer(ctx, m, [][]byte{obs}); err != nil {
			return out, fmt.Errorf("warm up frozen checkpoints: %w", err)
		}
	}
	for _, workers := range o.Workers {
		opt := setup.options
		opt.Roots, opt.PrefixWorkers, opt.Seed = o.Roots, workers, o.Seed
		opt.InferenceBatch, opt.BatchWait, opt.CacheMiB = 2048, 2*time.Millisecond, 256
		x, err := func() (prefixBankSeal, error) {
			b := neural.NewBatcher(ctx, opt.batcherConfig(), hub.Infer)
			defer b.Close()
			r := run{options: opt, rules: setup.rules, batcher: b, monitor: NewMonitor(o.Run, o.Generation+1, b)}
			plans := make([]datasetPlan, len(roster))
			for i, m := range roster {
				plans[i] = r.populationPlan(o.Generation+1, i, 850, m, roster, nil)
				plans[i].matchedRoster = roster
			}
			return r.buildPrefixBank(ctx, o.Generation+1, plans)
		}()
		if err != nil {
			return out, fmt.Errorf("prefix concurrency %d: %w", workers, err)
		}
		data, err := json.Marshal(x.Slots)
		if err != nil {
			return out, err
		}
		rep := x.Report
		c := PrefixBankBenchCase{Bank: rep, SelectionSHA: fmt.Sprintf("%x", sha256.Sum256(data)),
			PrefixRowsPerSecond: float64(rep.PrefixInference.Queries) / rep.PrefixSeconds}
		for _, l := range rep.Lines {
			for _, bin := range l.Bins {
				if bin.Hand > 10 {
					for k, n := range bin.Selected {
						c.LatePrecheckedPerMinuteHU3[k] += 60 * float64(n) / (rep.PrefixSeconds + rep.SelectionSeconds)
					}
				}
			}
		}
		out.Cases = append(out.Cases, c)
	}
	return out, nil
}
