package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"time"

	"pokerlab/internal/cfr"
	"pokerlab/internal/lab"
)

func auditPolicyScale(ctx context.Context, args []string) error {
	f := flag.NewFlagSet("audit-policy-scale", flag.ExitOnError)
	var o lab.PolicyScaleOptions
	policyExperimentFlags(f, &o)
	timeout := f.Duration("timeout", 20*time.Minute, "overall Policy scale audit deadline")
	_ = f.Parse(args)
	if f.NArg() > 0 || *timeout <= 0 {
		return fmt.Errorf("unexpected arguments or invalid timeout")
	}
	ctx, cancel := context.WithTimeout(ctx, *timeout)
	defer cancel()
	r, err := lab.AuditPolicyScale(ctx, o)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(r)
}

func policyExperimentFlags(f *flag.FlagSet, o *lab.PolicyScaleOptions) {
	f.StringVar(&o.Manifest, "manifest", "", "completed source run's manifest.json")
	f.IntVar(&o.Generation, "generation", 0, "generation with the frozen Strategy dataset; 0 selects the last")
	f.StringVar(&o.Directory, "out", "runs", "parent directory for isolated comparison artifacts")
	f.StringVar(&o.Python, "python", ".venv/bin/python", "local Python worker")
	f.StringVar(&o.Device, "device", "auto", "PyTorch device")
	f.IntVar(&o.Blocks, "seeds", 1024, "paired seed blocks per lineup")
	f.IntVar(&o.Workers, "workers", 64, "concurrent held-out blocks")
	f.Uint64Var(&o.Seed, "seed", 781423, "independent arena seed")
	f.Func("opponent-manifest", "repeat twice to include independently trained frozen lineups", func(path string) error {
		if path == "" || len(o.Opponents) == 2 {
			return fmt.Errorf("provide exactly two nonempty opponent manifests")
		}
		o.Opponents = append(o.Opponents, path)
		return nil
	})
}

func auditAdvantageScale(ctx context.Context, args []string) error {
	f := flag.NewFlagSet("audit-advantage-scale", flag.ExitOnError)
	var o lab.PolicyScaleOptions
	policyExperimentFlags(f, &o)
	curve := f.Bool("learning-curve", false, "cross both Advantage sizes with the original and full replay, at 256/1024/4096 steps")
	selectBlocks := f.Int("selection-seeds", 512, "paired development blocks for each curve point; --seeds are held out")
	timeout := f.Duration("timeout", 20*time.Minute, "overall Advantage scale audit deadline")
	_ = f.Parse(args)
	if f.NArg() > 0 || *timeout <= 0 {
		return fmt.Errorf("unexpected arguments or invalid timeout")
	}
	ctx, cancel := context.WithTimeout(ctx, *timeout)
	defer cancel()
	var r lab.AdvantageScaleReport
	var err error
	if *curve {
		r, err = lab.AuditAdvantageCurve(ctx, o, *selectBlocks)
	} else {
		r, err = lab.AuditAdvantageScale(ctx, o)
	}
	if err != nil {
		return err
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(r)
}

func auditPopulationBreeding(ctx context.Context, args []string) error {
	f := flag.NewFlagSet("audit-population-breeding", flag.ExitOnError)
	var o lab.PopulationBreedingOptions
	policyExperimentFlags(f, &o.PolicyScaleOptions)
	f.IntVar(&o.RegretRoots, "regret-roots", 384, "matched child bootstrap roots for each arm")
	f.IntVar(&o.StrategyRoots, "strategy-roots", 4096, "matched distillation roots for each child")
	f.IntVar(&o.SelectBlocks, "selection-seeds", 1024, "separate paired seed blocks for ranking the five slots")
	timeout := f.Duration("timeout", 30*time.Minute, "overall breeding audit deadline")
	_ = f.Parse(args)
	if f.NArg() > 0 || *timeout <= 0 {
		return fmt.Errorf("unexpected arguments or invalid timeout")
	}
	ctx, cancel := context.WithTimeout(ctx, *timeout)
	defer cancel()
	r, err := lab.AuditPopulationBreeding(ctx, o)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(r)
}

func auditPopulationHoldout(ctx context.Context, args []string) error {
	f := flag.NewFlagSet("audit-population-holdout", flag.ExitOnError)
	var o lab.PopulationHoldoutOptions
	policyExperimentFlags(f, &o.PolicyScaleOptions)
	f.StringVar(&o.ControlManifest, "control-manifest", "", "original published Policy manifest")
	f.IntVar(&o.ControlGeneration, "control-generation", 0, "original published Policy generation; 0 selects the last")
	f.StringVar(&o.ConfirmedReport, "confirmed-transfer", "", "confirmation report pinning the second Policy control")
	f.StringVar(&o.LabelBranchReport, "label-branch-report", "", "evaluate a separate candidate selected on the archived label-branch dev arena")
	f.Uint64Var(&o.SecondSeed, "second-seed", 0, "independent arena seed for the second control")
	timeout := f.Duration("timeout", 30*time.Minute, "overall holdout deadline")
	_ = f.Parse(args)
	if f.NArg() > 0 || *timeout <= 0 {
		return fmt.Errorf("unexpected arguments or invalid timeout")
	}
	ctx, cancel := context.WithTimeout(ctx, *timeout)
	defer cancel()
	r, err := lab.AuditPopulationHoldout(ctx, o)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(r)
}

func auditPopulationGates(ctx context.Context, args []string) error {
	f := flag.NewFlagSet("audit-population-gates", flag.ExitOnError)
	var o lab.PolicyScaleOptions
	policyExperimentFlags(f, &o)
	k := f.Int("per-kind", 3, "highest-ranked rejected teachers and Policies to retest per kind")
	timeout := f.Duration("timeout", 36*time.Minute, "overall gate retest deadline")
	_ = f.Parse(args)
	if f.NArg() > 0 || *timeout <= 0 {
		return fmt.Errorf("unexpected arguments or invalid timeout")
	}
	ctx, cancel := context.WithTimeout(ctx, *timeout)
	defer cancel()
	r, err := lab.AuditPopulationGates(ctx, o, *k)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(r)
}

func auditPopulationLabels(ctx context.Context, args []string) error {
	f := flag.NewFlagSet("audit-population-labels", flag.ExitOnError)
	var o lab.PopulationLabelBranchOptions
	policyExperimentFlags(f, &o.PolicyScaleOptions)
	f.StringVar(&o.RetestReport, "gate-retest-report", "", "completed arena retest selecting frozen teachers for the isolated label branch")
	timeout := f.Duration("timeout", 30*time.Minute, "overall label branch deadline")
	_ = f.Parse(args)
	if f.NArg() > 0 || *timeout <= 0 {
		return fmt.Errorf("unexpected arguments or invalid timeout")
	}
	ctx, cancel := context.WithTimeout(ctx, *timeout)
	defer cancel()
	r, err := lab.AuditPopulationLabelBranch(ctx, o)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(r)
}

func auditCohortStability(ctx context.Context, args []string) error {
	f := flag.NewFlagSet("audit-cohort-stability", flag.ExitOnError)
	var o lab.CohortStabilityOptions
	policyExperimentFlags(f, &o.PolicyScaleOptions)
	f.StringVar(&o.Run, "committed-run", "", "read a fixed cohort without stopping it (requires --through, replaces --manifest)")
	f.IntVar(&o.Through, "through", 0, "last committed iteration to include")
	f.IntVar(&o.Roots, "probe-roots", 640, "independent held-out roots, one decision per reached root, shared by all milestones")
	f.IntVar(&o.Rollouts, "reference-rollouts", 8, "reference continuations per legal action in a probe decision")
	f.Float64Var(&o.MinGap, "min-reference-gap", .125, "ignore ambiguous best-action labels below this gap for agreement")
	f.BoolVar(&o.CompareRolloutRNG, "compare-rollout-rng", false, "A/B shared vs separate action RNG for sibling branches at equal rollout counts")
	f.BoolVar(&o.LateProbeStrata, "late-probe-strata", false, "use legal preassigned late 3-max and HU roots")
	timeout := f.Duration("timeout", 40*time.Minute, "overall fixed stability audit deadline")
	_ = f.Parse(args)
	if f.NArg() > 0 || *timeout <= 0 {
		return fmt.Errorf("unexpected arguments or invalid timeout")
	}
	ctx, cancel := context.WithTimeout(ctx, *timeout)
	defer cancel()
	r, err := lab.AuditCohortStability(ctx, o)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(r)
}

func auditCohortReplay(ctx context.Context, args []string) error {
	f := flag.NewFlagSet("audit-cohort-replay", flag.ExitOnError)
	run := f.String("run", "", "fixed cohort run ID (may still be training)")
	through := f.Int("through", 0, "last committed iteration to inspect")
	timeout := f.Duration("timeout", 3*time.Minute, "overall audit deadline")
	_ = f.Parse(args)
	if f.NArg() > 0 || *timeout <= 0 {
		return fmt.Errorf("unexpected arguments or invalid timeout")
	}
	ctx, cancel := context.WithTimeout(ctx, *timeout)
	defer cancel()
	r, err := lab.AuditFixedReplay(ctx, *run, *through)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(r)
}

func auditCohortPrefix(ctx context.Context, args []string) error {
	f := flag.NewFlagSet("audit-cohort-prefix", flag.ExitOnError)
	var o lab.PrefixAuditOptions
	f.StringVar(&o.Run, "run", "", "durable fixed cohort run ID")
	f.IntVar(&o.Iteration, "iteration", 0, "committed cohort iteration used on both sides")
	f.IntVar(&o.Lineage, "lineage", -1, "lineage slot, -1 for all")
	f.IntVar(&o.Roots, "roots", 256, "paired roots per lineage")
	f.IntVar(&o.Workers, "workers", 64, "concurrent probe pairs")
	f.Float64Var(&o.Epsilon, "epsilon", .25, "uniform mixing at the first multi-action hero decision in the preassigned hand")
	timing := f.String("intervention", "preceding", "preassign the preceding or first hand for the intervention")
	f.Uint64Var(&o.Seed, "seed", 72188341, "independent paired root seed")
	f.StringVar(&o.Python, "python", ".venv/bin/python", "local Python inference worker")
	f.StringVar(&o.Device, "device", "cpu", "PyTorch device")
	timeout := f.Duration("timeout", 5*time.Minute, "overall prefix audit deadline")
	_ = f.Parse(args)
	if f.NArg() > 0 || *timeout <= 0 {
		return fmt.Errorf("unexpected arguments or invalid timeout")
	}
	ctx, cancel := context.WithTimeout(ctx, *timeout)
	defer cancel()
	o.Timing = cfr.PrefixIntervention(*timing)
	r, err := lab.AuditCohortPrefix(ctx, o)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(r)
}

func auditPolicyTransfer(ctx context.Context, args []string) error {
	f := flag.NewFlagSet("audit-policy-transfer", flag.ExitOnError)
	var o lab.PolicyTransferOptions
	policyExperimentFlags(f, &o.PolicyScaleOptions)
	f.StringVar(&o.CurveReport, "curve-report", "", "completed Advantage learning-curve report with the selected teachers and Strategy receipts")
	confirm := f.String("confirm-report", "", "evaluate the selected Policy from this completed transfer report without refitting")
	f.IntVar(&o.SelectionBlocks, "selection-seeds", 1024, "paired blocks for pre-holdout Policy selection")
	f.StringVar(&o.ReferenceManifest, "reference-manifest", "", "current published Policy run, optional separate holdout")
	f.IntVar(&o.ReferenceGeneration, "reference-generation", 0, "generation of the published reference, 0 selects the last")
	timeout := f.Duration("timeout", 24*time.Minute, "overall transfer audit deadline")
	_ = f.Parse(args)
	if f.NArg() > 0 || *timeout <= 0 {
		return fmt.Errorf("unexpected arguments or invalid timeout")
	}
	ctx, cancel := context.WithTimeout(ctx, *timeout)
	defer cancel()
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	if *confirm != "" {
		if o.CurveReport != "" {
			return fmt.Errorf("use either --curve-report or --confirm-report")
		}
		r, err := lab.ConfirmPolicyTransfer(ctx, o, *confirm)
		if err != nil {
			return err
		}
		return enc.Encode(r)
	}
	r, err := lab.AuditPolicyTransfer(ctx, o)
	if err != nil {
		return err
	}
	return enc.Encode(r)
}

func auditPolicyTune(ctx context.Context, args []string) error {
	f := flag.NewFlagSet("audit-policy-tune", flag.ExitOnError)
	var o lab.PolicyTuneOptions
	policyExperimentFlags(f, &o.PolicyScaleOptions)
	f.IntVar(&o.ValidationRoots, "validation-roots", 1024, "fresh frozen-teacher tournaments for CE selection")
	f.Uint64Var(&o.ValidationSeed, "validation-seed", 6734647, "teacher validation seed")
	f.StringVar(&o.ReferenceManifest, "reference-manifest", "", "external published Policy run to compare against")
	f.IntVar(&o.Reference, "reference-generation", 0, "external reference generation, 0 selects the last")
	f.BoolVar(&o.OmitLatestTeacher, "omit-latest-teacher", false, "paired arena of the baseline versus the same fit without the last admitted teacher; skips LR sweep")
	f.BoolVar(&o.ReplayFactorial, "replay-factorial", false, "cross 1x/4x steps with uniform or capped geometry/street loss weights on one frozen corpus")
	f.IntVar(&o.CoverageRoots, "replay-coverage-roots", 0, "equal-row ordinary vs postflop supplements from this many fresh frozen-teacher trajectories")
	f.IntVar(&o.CoverageRows, "replay-coverage-rows", 0, "rows per matched replay supplement (default 4096 when coverage is enabled)")
	timeout := f.Duration("timeout", 20*time.Minute, "overall Policy tuning audit deadline")
	_ = f.Parse(args)
	if f.NArg() > 0 || *timeout <= 0 {
		return fmt.Errorf("unexpected arguments or invalid timeout")
	}
	ctx, cancel := context.WithTimeout(ctx, *timeout)
	defer cancel()
	r, err := lab.AuditPolicyTune(ctx, o)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(r)
}
