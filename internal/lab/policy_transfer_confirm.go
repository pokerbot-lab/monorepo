package lab

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/wire"
)

const policyTransferConfirmationDomain = 877

type PolicyTransferConfirmation struct {
	Protocol     string                `json:"protocol"`
	Options      PolicyTransferOptions `json:"options"`
	Directory    string                `json:"artifact_directory"`
	Screening    string                `json:"screening_report"`
	ScreeningSHA string                `json:"screening_report_sha256"`
	Candidate    string                `json:"frozen_candidate"`
	Reference    string                `json:"frozen_reference"`
	Gate         string                `json:"confirmation_gate"`
	Opponents    []LearnedOpponent     `json:"new_learned_opponents"`
	Device       string                `json:"device,omitempty"`
	Results      []cfr.Score           `json:"results,omitempty"`
	Passed       bool                  `json:"passed_confirmation_gate"`
}

// ConfirmPolicyTransfer reuses the exact preselected Policy. Neither
// training fit nor rollout labels are recomputed during confirmation.
func ConfirmPolicyTransfer(ctx context.Context, o PolicyTransferOptions, path string) (PolicyTransferConfirmation, error) {
	var out PolicyTransferConfirmation
	if path == "" || o.Directory == "" || o.Python == "" || o.Workers < 1 || o.Workers > 512 ||
		o.Blocks < 1024 || o.Blocks > 8192 || len(o.Opponents) != 2 {
		return out, fmt.Errorf("confirmation requires two new opponent manifests and 1024–8192 paired blocks")
	}
	f, err := os.Open(path)
	if err != nil {
		return out, err
	}
	data, err := io.ReadAll(io.LimitReader(f, 4<<20+1))
	_ = f.Close()
	if err != nil {
		return out, err
	}
	if len(data) > 4<<20 {
		return out, fmt.Errorf("screening report exceeds 4 MiB")
	}
	var screening PolicyTransferReport
	if err := json.Unmarshal(data, &screening); err != nil {
		return out, err
	}
	prior := screening.Options
	if screening.Protocol != "fixed-observation-policy-transfer-v1" || !curveDigest(screening.Reference) ||
		screening.Architecture != policyArchitecture(256, 5) || !populationPromote(screening.SelectedVsCurrent) ||
		o.Seed == prior.Seed || o.Manifest != "" && o.Manifest != prior.Manifest ||
		o.Generation != 0 && o.Generation != prior.Generation ||
		o.ReferenceManifest != "" && o.ReferenceManifest != prior.ReferenceManifest ||
		o.ReferenceGeneration != 0 && o.ReferenceGeneration != prior.ReferenceGeneration {
		return out, fmt.Errorf("screening gate not met or confirmation changes the pinned comparison")
	}
	candidate, err := transferSelectedModel(screening)
	if err != nil {
		return out, err
	}
	o.Manifest, o.Generation = prior.Manifest, prior.Generation
	o.ReferenceManifest, o.ReferenceGeneration = prior.ReferenceManifest, prior.ReferenceGeneration
	o.SelectionBlocks = 0
	source, err := readPolicyAuditManifest(o.Manifest)
	if err != nil {
		return out, err
	}
	if source.Status.Run != screening.SourceRun || o.ReferenceManifest == "" || o.ReferenceGeneration < 1 {
		return out, fmt.Errorf("missing or mismatched screening manifests")
	}
	controlOpt := PolicyAuditOptions{Generation: o.Generation, ControlManifest: o.ReferenceManifest, Control: o.ReferenceGeneration}
	control, err := resolveAuditControl(ctx, source, &controlOpt)
	if err != nil {
		return out, err
	}
	if control.model.GetId() != screening.Reference {
		return out, fmt.Errorf("confirmation would use different reference weights")
	}
	rivals, err := loadLearnedOpponents(ctx, source, o.Opponents, *control.source)
	if err != nil {
		return out, err
	}
	for _, r := range rivals {
		for _, used := range screening.Rivals {
			if r.TrainingSeed == used.TrainingSeed || r.Checkpoint == used.Checkpoint || r.Run == used.Run {
				return out, fmt.Errorf("confirmation opponent was already used for screening")
			}
		}
	}
	dir, err := filepath.Abs(o.Directory)
	if err != nil {
		return out, err
	}
	if err := os.MkdirAll(dir, 0755); err != nil {
		return out, err
	}
	dir, err = os.MkdirTemp(dir, "policy-transfer-confirm-")
	if err != nil {
		return out, err
	}
	sum := sha256.Sum256(data)
	out = PolicyTransferConfirmation{Protocol: "frozen-policy-transfer-confirmation-v1", Options: o,
		Directory: dir, Screening: path, ScreeningSHA: hex.EncodeToString(sum[:]), Candidate: candidate.Id, Reference: control.model.Id,
		Gate: "mean of per-lineup 95% lower bounds above 0 pp and every lower bound at least -2 pp"}
	candidate, err = stageTransferModel(ctx, dir, "selected-candidate", candidate)
	if err != nil {
		return out, err
	}
	control.model, err = stagePolicyModel(ctx, dir, "published-reference", control.model, control.objects)
	if err != nil {
		return out, err
	}
	for i := range rivals {
		r := &rivals[i]
		out.Opponents = append(out.Opponents, r.LearnedOpponent)
		r.model, err = stagePolicyModel(ctx, dir, fmt.Sprintf("opponent-%d", i), r.model, r.objects)
		if err != nil {
			return out, err
		}
	}
	if err := writeJSON(filepath.Join(dir, "plan.json"), out); err != nil {
		return out, err
	}
	hub := neural.NewHub()
	device, stop, err := startAuditWorker(ctx, hub, o.Python, o.Device, 2+len(rivals))
	if err != nil {
		return out, err
	}
	defer stop()
	out.Device = device
	b := neural.NewBatcher(ctx, auditBatchConfig(), hub.Infer)
	defer b.Close()
	lineups := advantageAuditLineups(b, rivals)
	out.Results, err = evaluateFrozenPair(ctx, source.Rules, o.PolicyScaleOptions, b, lineups,
		candidate, control.model, policyTransferConfirmationDomain, o.Blocks)
	if err != nil {
		return out, err
	}
	out.Passed = populationPromote(out.Results)
	log.Printf("Policy transfer confirmation: %s; %+.2f pp; passed=%v", dir, populationArenaMean(out.Results), out.Passed)
	return out, writeJSON(filepath.Join(dir, "report.json"), out)
}

func transferSelectedModel(screening PolicyTransferReport) (*wire.Model, error) {
	for _, a := range screening.Arms {
		if a.Name == screening.Selected {
			m := a.Trained.GetModel()
			if m.GetHead() == "policy" && curveDigest(m.GetId()) && filepath.IsAbs(m.GetPath()) {
				return m, nil
			}
		}
	}
	return nil, fmt.Errorf("no SHA-pinned selected Policy in screening")
}
