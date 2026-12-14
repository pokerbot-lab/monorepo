package lab

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"strings"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
	"pokerlab/internal/ledger"
	"pokerlab/internal/neural"
	"pokerlab/internal/wire"
)

const (
	policyTransferSelectionDomain = 874
	policyTransferHoldoutDomain   = 875
	policyTransferReferenceDomain = 876
)

type PolicyTransferOptions struct {
	PolicyScaleOptions
	CurveReport         string `json:"curve_report"`
	SelectionBlocks     int    `json:"selection_seed_blocks"`
	ReferenceManifest   string `json:"reference_manifest,omitempty"`
	ReferenceGeneration int    `json:"reference_generation,omitempty"`
}

type PolicyTransferArm struct {
	Name    string                 `json:"name"`
	Teacher string                 `json:"solo_teacher,omitempty"`
	Targets *PolicyTransferTargets `json:"relabeled_targets,omitempty"`
	Shards  []ScaleShard           `json:"strategy_shards,omitempty"`
	Trained *wire.Trained          `json:"trained,omitempty"`
	Dev     []cfr.Score            `json:"vs_mixture_on_selection,omitempty"`
}

type PolicyTransferReport struct {
	Protocol          string                `json:"protocol"`
	Options           PolicyTransferOptions `json:"options"`
	SourceRun         string                `json:"source_run"`
	CurveSHA256       string                `json:"curve_report_sha256"`
	Directory         string                `json:"artifact_directory"`
	Device            string                `json:"device"`
	Architecture      PolicyArchitecture    `json:"architecture"`
	Seed              uint64                `json:"optimizer_seed"`
	Steps             int                   `json:"optimizer_steps"`
	Batch             int                   `json:"optimizer_minibatch"`
	Reservoir         int                   `json:"reservoir"`
	LearningRate      float64               `json:"policy_learning_rate_override"`
	OriginalPolicy    string                `json:"original_mixture_policy"`
	Mixture           []FrozenTeacher       `json:"frozen_mixture_recipe"`
	Reference         string                `json:"published_reference,omitempty"`
	Rivals            []LearnedOpponent     `json:"independent_opponents,omitempty"`
	OrderedObs        string                `json:"ordered_observations_sha256"`
	Rows              int64                 `json:"strategy_rows"`
	Arms              [3]PolicyTransferArm  `json:"arms"`
	Selected          string                `json:"selected_before_holdout,omitempty"`
	LargeVsMix        []cfr.Score           `json:"large_solo_vs_mixture"`
	LargeVsSmall      []cfr.Score           `json:"large_solo_vs_small_solo"`
	SelectedVsCurrent []cfr.Score           `json:"selected_vs_reference,omitempty"`
}

// AuditPolicyTransfer keeps the Strategy behavior trajectories of the
// large teacher's actual mixture, including its source labels. Compare
// those labels to answers from each frozen teacher on the same inputs.
func AuditPolicyTransfer(ctx context.Context, o PolicyTransferOptions) (PolicyTransferReport, error) {
	var out PolicyTransferReport
	if o.CurveReport == "" || o.Directory == "" || o.Python == "" || o.Workers < 1 || o.Workers > 512 ||
		o.Blocks < 2 || o.Blocks > 8192 || o.SelectionBlocks < 2 || o.SelectionBlocks > 8192 ||
		len(o.Opponents) != 0 && len(o.Opponents) != 2 || o.ReferenceManifest == "" && o.ReferenceGeneration != 0 {
		return out, fmt.Errorf("invalid Policy transfer audit settings")
	}
	digest, err := inspectArtifact(ctx, o.CurveReport)
	if err != nil {
		return out, err
	}
	if digest.Bytes > 4<<20 {
		return out, fmt.Errorf("curve report exceeds 4 MiB")
	}
	data, err := os.ReadFile(o.CurveReport)
	if err != nil {
		return out, err
	}
	var curve AdvantageScaleReport
	if err := json.Unmarshal(data, &curve); err != nil {
		return out, err
	}
	if curve.Protocol != "fixed-regret-advantage-steps-by-replay-v1" || curve.Curve == nil || len(curve.AdvantageResults) == 0 ||
		len(curve.PolicyResults) == 0 {
		return out, fmt.Errorf("transfer audit requires a completed Advantage learning curve")
	}
	if o.Manifest == "" {
		o.Manifest = curve.Options.Manifest
	}
	if o.Generation == 0 {
		o.Generation = curve.Options.Generation
	}
	source, err := readPolicyAuditManifest(o.Manifest)
	if err != nil {
		return out, err
	}
	opt := source.Options
	w, layers := opt.policyShape()
	it := o.Generation
	if it != curve.Options.Generation || it < 1 || it > min(64, len(source.Status.History)) || source.Status.Run != curve.Run ||
		opt.PopulationSize != 0 || curve.Seed != poker.Seed(opt.Seed, 130, uint64(it)) ||
		curve.BatchSize != 64 || opt.TrainBatch != 64 || curve.PolicySteps != opt.policyStepBudget() ||
		opt.Reservoir < opt.TrainBatch || curve.PolicySteps < 1 || curve.PolicySteps > 4096 || w != 256 || layers != 5 ||
		curve.ReferenceAdvantage != source.Status.History[it-1].Advantage.GetModel().GetId() {
		return out, fmt.Errorf("curve does not match the source manifest or Policy recipe")
	}
	mixture, err := frozenStrategyTeachers(source.Status.History, it)
	if err != nil {
		return out, err
	}
	if len(mixture) < 2 || len(mixture) != len(curve.Teachers) {
		return out, fmt.Errorf("curve is missing the source teacher mixture")
	}
	for i, t := range mixture {
		if curve.Teachers[i] != (FrozenTeacher{checkpointName(t.model), t.weight}) {
			return out, fmt.Errorf("curve does not match source teacher %d", i)
		}
	}
	teachers, err := curveTransferTeachers(curve)
	if err != nil {
		return out, err
	}
	original := curve.Arms[1]
	rows := original.Policy.GetSeen()
	if original.Policy.GetModel().GetHead() != "policy" || !curveDigest(original.Policy.GetModel().GetId()) ||
		original.Policy.GetPolicyInitialized() || original.Policy.GetPolicyLearningRate() != opt.PolicyLearningRate ||
		rows < 64 || rows > 1_000_000 || uint64(rows) != original.Strategy.Examples || len(original.StrategyData) == 0 {
		return out, fmt.Errorf("missing the original large mixture replay or Policy receipt")
	}

	var external policyAuditControl
	var other []manifest
	if o.ReferenceManifest != "" {
		ctrl := PolicyAuditOptions{Generation: it, ControlManifest: o.ReferenceManifest, Control: o.ReferenceGeneration}
		external, err = resolveAuditControl(ctx, source, &ctrl)
		if err != nil {
			return out, err
		}
		o.ReferenceGeneration = ctrl.Control
		other = append(other, *external.source)
	}
	rivals, err := loadLearnedOpponents(ctx, source, o.Opponents, other...)
	if err != nil {
		return out, err
	}
	base, err := filepath.Abs(o.Directory)
	if err != nil {
		return out, err
	}
	if err := os.MkdirAll(base, 0755); err != nil {
		return out, err
	}
	dir, err := os.MkdirTemp(base, "policy-transfer-")
	if err != nil {
		return out, err
	}
	out = PolicyTransferReport{Protocol: "fixed-observation-policy-transfer-v1", Options: o, SourceRun: curve.Run,
		CurveSHA256: digest.Digest, Directory: dir, Architecture: policyArchitecture(w, layers), Seed: curve.Seed,
		Steps: curve.PolicySteps, Batch: opt.TrainBatch, Reservoir: opt.Reservoir, LearningRate: opt.PolicyLearningRate,
		Rows: rows, OriginalPolicy: original.Policy.GetModel().GetId(), Reference: external.model.GetId(),
		Mixture: append([]FrozenTeacher(nil), curve.Teachers...)}
	out.Mixture[len(out.Mixture)-1].ID = teachers[1].GetId()
	out.Arms = [3]PolicyTransferArm{
		{Name: "large-mixture"},
		{Name: "large-solo", Teacher: teachers[1].GetId()},
		{Name: "small-solo", Teacher: teachers[0].GetId()},
	}
	for i, m := range teachers {
		teachers[i], err = stageTransferModel(ctx, dir, fmt.Sprintf("selected-teacher-%d", i), m)
		if err != nil {
			return out, err
		}
	}
	var paths []string
	var receipts []ledger.Artifact
	for _, s := range original.StrategyData {
		if !filepath.IsAbs(s.LocalPath) || !strings.HasSuffix(s.LocalPath, ".parquet") || !curveDigest(s.SHA256) {
			return out, fmt.Errorf("invalid large mixture shard receipt")
		}
		paths = append(paths, s.LocalPath)
		receipts = append(receipts, ledger.Artifact{Digest: s.SHA256, Bytes: s.Bytes})
	}
	paths, out.Arms[0].Shards, err = stagePolicyShards(ctx, dir, paths, receipts, nil)
	if err != nil {
		return out, err
	}
	out.OrderedObs, rows, err = transferObservationDigest(ctx, paths)
	if err != nil {
		return out, err
	}
	if rows != out.Rows {
		return out, fmt.Errorf("large mixture replay row count differs from the curve")
	}
	if external.model != nil {
		external.model, err = stagePolicyModel(ctx, dir, "published-reference", external.model, external.objects)
		if err != nil {
			return out, err
		}
	}
	for i := range rivals {
		r := &rivals[i]
		out.Rivals = append(out.Rivals, r.LearnedOpponent)
		r.model, err = stagePolicyModel(ctx, dir, fmt.Sprintf("rival-%d", i), r.model, r.objects)
		if err != nil {
			return out, err
		}
	}
	if err := writeJSON(filepath.Join(dir, "plan.json"), out); err != nil {
		return out, err
	}
	hub := neural.NewHub()
	device, stop, err := startAuditWorker(ctx, hub, o.Python, o.Device, 6+len(rivals))
	if err != nil {
		return out, err
	}
	defer stop()
	out.Device = device
	log.Printf("Policy transfer: %s; %d frozen observations", dir, rows)
	for i := range out.Arms {
		a := &out.Arms[i]
		inputs := paths
		if i != 0 {
			dest := filepath.Join(dir, a.Name)
			if err := os.Mkdir(dest, 0700); err != nil {
				return out, err
			}
			var stats PolicyTransferTargets
			inputs, a.Shards, stats, err = relabelTransferReplay(ctx, dest, paths, teachers[2-i], hub.Infer)
			if err != nil {
				return out, err
			}
			a.Targets = &stats
			sum, n, err := transferObservationDigest(ctx, inputs)
			if err != nil {
				return out, err
			}
			if sum != out.OrderedObs || n != rows || stats.Rows != rows {
				return out, fmt.Errorf("%s changed training observations or row order", a.Name)
			}
			log.Printf("Policy transfer %s: %d rows changed labels, mean TV %.4f", a.Name, stats.Changed, stats.Variation)
		}
		a.Trained, err = verifiedLocalFit(ctx, hub, &wire.Training{Head: "policy", Output: filepath.Join(dir, a.Name+".pt"),
			Shards: inputs, Seed: out.Seed, Steps: int32(out.Steps), BatchSize: int32(out.Batch),
			ReservoirSize: int32(out.Reservoir), Width: int32(w), Blocks: int32(layers), PolicyLearningRate: out.LearningRate}, rows)
		if err != nil {
			return out, err
		}
		if i == 0 && a.Trained.GetModel().GetId() != out.OriginalPolicy {
			return out, fmt.Errorf("mixture fit did not reproduce the curve's original Policy (use the original backend)")
		}
		log.Printf("Policy transfer %s: %.12s loss %.5f", a.Name, a.Trained.GetModel().GetId(), a.Trained.GetLoss())
	}
	if err := writeJSON(filepath.Join(dir, "fits.json"), out); err != nil {
		return out, err
	}
	b := neural.NewBatcher(ctx, auditBatchConfig(), hub.Infer)
	defer b.Close()
	lineups := advantageAuditLineups(b, rivals)
	play := func(label string, candidate, control *wire.Model, domain uint64, blocks int) ([]cfr.Score, error) {
		r, err := evaluateFrozenPair(ctx, source.Rules, o.PolicyScaleOptions, b, lineups, candidate, control, domain, blocks)
		if err == nil {
			log.Printf("Policy transfer %s: %+.2f pp", label, populationArenaMean(r))
		}
		return r, err
	}
	mixed, large, small := out.Arms[0].Trained.GetModel(), out.Arms[1].Trained.GetModel(), out.Arms[2].Trained.GetModel()
	best, mean := 0, 0.
	for i := range out.Arms {
		a := &out.Arms[i]
		a.Dev, err = play("selection "+a.Name, a.Trained.GetModel(), mixed, policyTransferSelectionDomain, o.SelectionBlocks)
		if err != nil {
			return out, err
		}
		if delta := populationArenaMean(a.Dev); delta > mean {
			best, mean = i, delta
		}
	}
	out.Selected = out.Arms[best].Name
	if err := writeJSON(filepath.Join(dir, "selection.json"), out); err != nil {
		return out, err
	}
	out.LargeVsMix, err = play("holdout large solo / mixture", large, mixed, policyTransferHoldoutDomain, o.Blocks)
	if err != nil {
		return out, err
	}
	out.LargeVsSmall, err = play("holdout large solo / small solo", large, small, policyTransferHoldoutDomain, o.Blocks)
	if err != nil {
		return out, err
	}
	if external.model != nil {
		out.SelectedVsCurrent, err = play("holdout selected / published", out.Arms[best].Trained.GetModel(),
			external.model, policyTransferReferenceDomain, o.Blocks)
		if err != nil {
			return out, err
		}
	}
	return out, writeJSON(filepath.Join(dir, "report.json"), out)
}

func curveTransferTeachers(curve AdvantageScaleReport) ([2]*wire.Model, error) {
	var teachers [2]*wire.Model
	for i, arm := range curve.Arms {
		m := arm.Advantage.GetModel()
		var matched bool
		architecture := [2]PolicyArchitecture{policyArchitecture(128, 3), policyArchitecture(256, 5)}[i]
		if m.GetHead() != "advantage" || !curveDigest(m.GetId()) || !filepath.IsAbs(m.GetPath()) ||
			arm.Architecture != architecture {
			return teachers, fmt.Errorf("invalid curve teacher")
		}
		for _, point := range curve.Curve.Points {
			if point.Name == curve.Curve.Selected[i] && point.Architecture == architecture && point.Trace != nil &&
				point.Trace.SHA256 == m.Id && point.Trace.ModelPath == m.Path {
				matched = true
			}
		}
		if !matched {
			return teachers, fmt.Errorf("curve teacher differs from the held-out selection")
		}
		teachers[i] = m
	}
	return teachers, nil
}

func stageTransferModel(ctx context.Context, dir, name string, m *wire.Model) (*wire.Model, error) {
	path := filepath.Join(dir, name+".pt")
	err := stageScaleCopy(ctx, path, func(dst io.Writer) error {
		f, err := os.Open(m.Path)
		if err != nil {
			return err
		}
		defer f.Close()
		_, err = io.Copy(dst, contextReader{ctx, io.LimitReader(f, (128<<20)+1)})
		return err
	}, m.Id, 0)
	if err != nil {
		return nil, err
	}
	return &wire.Model{Id: m.Id, Path: path, Head: m.Head, ProfileId: m.ProfileId, ExactBlindClock: m.ExactBlindClock,
		StableAdvantageInference: m.StableAdvantageInference}, nil
}
