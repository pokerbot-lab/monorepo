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

func auditPolicy(ctx context.Context, args []string) error {
	f := flag.NewFlagSet("audit-policy", flag.ExitOnError)
	var o lab.PolicyAuditOptions
	f.StringVar(&o.Manifest, "manifest", "", "completed source run's manifest.json")
	f.StringVar(&o.ControlManifest, "control-manifest", "", "optional completed run containing the control Policy")
	f.IntVar(&o.Generation, "generation", 0, "candidate generation; 0 selects the last")
	f.IntVar(&o.Control, "control", 0, "control Policy generation; 0 selects the preceding one, or the final external one")
	f.StringVar(&o.Python, "python", ".venv/bin/python", "local Python worker")
	f.StringVar(&o.Device, "device", "auto", "PyTorch device: auto, cpu or cuda")
	f.IntVar(&o.Seeds, "seeds", 512, "paired seed blocks per lineup")
	f.BoolVar(&o.MatchedStages, "matched-stages", false, "compare Policy, latest Advantage and admitted teacher mix to the same roles in --control-manifest")
	f.BoolVar(&o.TeacherAdmission, "teacher-admission-diagnostic", false, "measure latest teacher and proposed mixture directly against the prior mixture; no change to training")
	f.BoolVar(&o.StudentOnly, "student-only", false, "play only the frozen Policy against the control, on anchors and any learned lineups")
	f.IntVar(&o.TrajectoryRoots, "trajectory-roots", 0, "extra paired seed blocks comparing teacher- and student-driven decisions")
	f.StringVar(&o.TrajectoryPatch, "trajectory-patch", "", "offline substitution A/B: hu-preflop-observed, hu-preflop-transition, hu-postflop, hu-preflop, or 3max-postflop")
	f.Func("opponent-manifest", "completed run with a different training seed; repeat twice for the learned-opponent audit", func(path string) error {
		if path == "" || len(o.OpponentManifests) == 2 {
			return fmt.Errorf("provide exactly two nonempty opponent manifest paths")
		}
		o.OpponentManifests = append(o.OpponentManifests, path)
		return nil
	})
	f.IntVar(&o.Workers, "workers", 128, "concurrent seed blocks")
	f.Uint64Var(&o.Seed, "seed", 7919, "independent audit seed")
	timeout := f.Duration("timeout", 5*time.Minute, "overall audit deadline")
	_ = f.Parse(args)
	if f.NArg() > 0 || *timeout <= 0 {
		return fmt.Errorf("unexpected positional arguments or invalid timeout")
	}
	ctx, cancel := context.WithTimeout(ctx, *timeout)
	defer cancel()
	result, err := lab.AuditPolicy(ctx, o)
	if err != nil {
		return err
	}
	out := json.NewEncoder(os.Stdout)
	out.SetIndent("", "  ")
	return out.Encode(result)
}
