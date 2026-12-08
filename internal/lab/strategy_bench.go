package lab

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"path/filepath"

	"pokerlab/internal/wire"

	"google.golang.org/protobuf/proto"
)

type StrategyBenchOptions struct {
	RegretBenchOptions
	RootCases []int `json:"root_worker_cases"`
}

type StrategyBenchCase struct {
	RootWorkers int `json:"root_workers"`
	RegretBenchCase
}

type StrategyBenchReport struct {
	Protocol  string               `json:"protocol"`
	SourceRun string               `json:"source_run"`
	Options   StrategyBenchOptions `json:"options"`
	Models    []*wire.Model        `json:"models"`
	RootPlan  string               `json:"root_plan_sha256"`
	Cases     []StrategyBenchCase  `json:"cases"`
}

func BenchStrategy(ctx context.Context, o StrategyBenchOptions) (*StrategyBenchReport, error) {
	if len(o.RootCases) < 2 || len(o.RootCases) > 4 || o.CompareAffinity || o.ComparePriority {
		return nil, fmt.Errorf("Strategy benchmark needs 2–4 root worker cases and no other scheduling changes")
	}
	seen := make(map[int]bool)
	for _, n := range o.RootCases {
		check := o.RegretBenchOptions
		check.RolloutCases, check.RootWorkers = []int{0}, n
		if err := check.validate(); err != nil {
			return nil, err
		}
		if seen[n] || n > o.ShardSize {
			return nil, fmt.Errorf("duplicate Strategy case or root workers exceed shard size: %d", n)
		}
		seen[n] = true
	}
	source, err := readPolicyAuditManifest(o.Manifest)
	if err != nil {
		return nil, err
	}
	if o.Generation == 0 {
		o.Generation = len(source.Status.History)
	}
	if o.Generation < 1 || o.Generation > min(64, len(source.Status.History)) {
		return nil, fmt.Errorf("choose a published Strategy generation up to 64")
	}
	plan, models, digest, err := strategyBenchPlan(source, o)
	if err != nil {
		return nil, err
	}
	objects, err := verifyBenchModels(ctx, source, models)
	if err != nil {
		return nil, err
	}
	dir, err := os.MkdirTemp("", "pokerlab-strategy-bench-")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(dir)
	report := &StrategyBenchReport{Protocol: "frozen-multiversion-strategy-v1", SourceRun: source.Status.Run,
		Options: o, Models: models, RootPlan: digest}
	var first *RegretBenchCase
	var used int64
	for i, n := range o.RootCases {
		if err := ctx.Err(); err != nil {
			return report, err
		}
		caseDir := filepath.Join(dir, fmt.Sprintf("case-%02d", i))
		if err := os.Mkdir(caseDir, 0700); err != nil {
			return report, err
		}
		config := o.RegretBenchOptions
		config.RootWorkers = n
		log.Printf("Strategy benchmark: %d streams, %d root slots per shard", o.Shards, n)
		caseCtx, cancel := context.WithTimeout(ctx, o.CaseTimeout)
		c, bytes, err := runTraversalBenchCase(caseCtx, config, source.Rules, models, objects, plan, caseDir,
			"strategy", o.Generation, regretBenchVariant{}, used)
		used = bytes
		if err == nil {
			if first == nil {
				ref := c
				first = &ref
			} else {
				c.VsFirst, err = compareRegrets(caseCtx, *first, c)
				if err == nil && !c.VsFirst.SameObservations {
					err = fmt.Errorf("root-concurrency case changed the ordered Strategy observations")
				}
			}
		}
		cancel()
		if err != nil {
			c.Complete, c.Error = false, err.Error()
		}
		report.Cases = append(report.Cases, StrategyBenchCase{n, c})
	}
	return report, nil
}

func strategyBenchPlan(source manifest, o StrategyBenchOptions) (datasetPlan, []*wire.Model, string, error) {
	history := source.Status.History
	teachers, err := frozenStrategyTeachers(history, o.Generation)
	if err != nil {
		return datasetPlan{}, nil, "", err
	}
	current := teachers[len(teachers)-1].model
	roster, err := frozenStrategyRoster(history, o.Generation, current, source.Options.LeagueCurrentShare)
	if err != nil {
		return datasetPlan{}, nil, "", err
	}
	staging := run{options: Options{Seed: o.Seed}}
	var draws leagueDraws
	plan := staging.strategyPlan(o.Generation, strategyTrainDomain, current, teachers, roster, &draws)
	rules, err := json.Marshal(source.Rules)
	if err != nil {
		return datasetPlan{}, nil, "", err
	}
	h := sha256.New()
	var models []*wire.Model
	seen := make(map[string]*wire.Model)
	for begin := 0; begin < o.Roots; begin += o.ShardSize {
		job, _ := plan.job("fingerprint", "strategy", rules, o.Generation, begin, min(begin+o.ShardSize, o.Roots))
		data, err := proto.MarshalOptions{Deterministic: true}.Marshal(job)
		if err != nil {
			return datasetPlan{}, nil, "", err
		}
		h.Write(binary.LittleEndian.AppendUint64(nil, uint64(len(data))))
		h.Write(data)
	}
	add := func(m *wire.Model) error {
		if m == nil {
			return nil
		}
		if old := seen[m.Id]; old != nil {
			if !proto.Equal(old, m) {
				return fmt.Errorf("conflicting Strategy model descriptors")
			}
			return nil
		}
		seen[m.Id] = m
		models = append(models, m)
		return nil
	}
	for _, t := range teachers {
		if err := add(t.model); err != nil {
			return datasetPlan{}, nil, "", err
		}
	}
	for _, m := range roster.members {
		if err := add(m.Model); err != nil {
			return datasetPlan{}, nil, "", err
		}
	}
	return plan, models, hex.EncodeToString(h.Sum(nil)), nil
}
