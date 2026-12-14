package lab

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"path/filepath"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
	"pokerlab/internal/ledger"
	"pokerlab/internal/neural"
	"pokerlab/internal/objectstore"
	"pokerlab/internal/wire"
)

type PopulationHoldoutOptions struct {
	PolicyScaleOptions
	ControlManifest   string `json:"control_manifest"`
	ControlGeneration int    `json:"control_generation"`
	ConfirmedReport   string `json:"confirmed_transfer_report"`
	SecondSeed        uint64 `json:"second_control_seed"`
	LabelBranchReport string `json:"label_branch_report,omitempty"`
}

type PopulationHoldoutReport struct {
	Protocol    string                   `json:"protocol"`
	Options     PopulationHoldoutOptions `json:"options"`
	Directory   string                   `json:"artifact_directory"`
	Run         string                   `json:"source_run"`
	SourceState string                   `json:"source_state"`
	Generations int                      `json:"committed_generations"`
	Candidate   string                   `json:"candidate"`
	Champion    string                   `json:"champion"`
	LabelSource string                   `json:"label_branch_member,omitempty"`
	LabelSHA    string                   `json:"label_branch_report_sha256,omitempty"`
	Controls    [2]string                `json:"controls"`
	Opponents   []LearnedOpponent        `json:"opponents"`
	Device      string                   `json:"device,omitempty"`
	VsPublished []cfr.Score              `json:"vs_published_policy,omitempty"`
	VsConfirmed []cfr.Score              `json:"vs_confirmed_transfer,omitempty"`
}

// AuditPopulationHoldout reads only committed generations. A timed-out
// run can be evaluated without extending, resuming or editing its ledger.
func AuditPopulationHoldout(ctx context.Context, o PopulationHoldoutOptions) (PopulationHoldoutReport, error) {
	var out PopulationHoldoutReport
	if o.Manifest == "" || o.Directory == "" || o.Python == "" || o.Workers < 1 || o.Workers > 512 ||
		o.Blocks < 2 || o.Blocks > 8192 || o.Seed == o.SecondSeed || len(o.Opponents) != 2 ||
		o.ControlManifest == "" || o.ConfirmedReport == "" {
		return out, fmt.Errorf("holdout needs a population manifest, both controls and two distinct arena seeds")
	}
	source, state, objects, err := loadStoppedPopulation(ctx, o.Manifest)
	if err != nil {
		return out, err
	}
	n := len(source.Status.History)
	champ := source.Status.History[n-1]
	candidate := champ.Policy.GetModel()
	protocol := "last-committed-population-holdout-v1"
	var labelMember, labelSHA string
	if o.LabelBranchReport == "" {
		if o.Generation != 0 && o.Generation != n || candidate.GetHead() != "policy" {
			return out, fmt.Errorf("holdout must use the last committed population champion")
		}
		o.Generation = n
	} else {
		if o.Generation != 0 {
			return out, fmt.Errorf("label-branch confirmation selects only from its archived dev report")
		}
		selected, sha, err := selectLabelBranchCandidate(o, source)
		if err != nil {
			return out, err
		}
		candidate, labelMember, labelSHA, o.Generation = selected.Policy.GetModel(), selected.Member, sha, selected.Generation
		protocol = "separate-population-label-branch-holdout-v1"
	}
	ctrl := PolicyAuditOptions{Generation: o.Generation, ControlManifest: o.ControlManifest, Control: o.ControlGeneration}
	published, err := resolveAuditControl(ctx, source, &ctrl)
	if err != nil {
		return out, err
	}
	o.ControlGeneration = ctrl.Control
	other, err := readConfirmedTransfer(o.ConfirmedReport, published.model.GetId())
	if err != nil {
		return out, err
	}
	rivals, err := loadLearnedOpponents(ctx, source, o.Opponents, *published.source)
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
	dir, err := os.MkdirTemp(base, "population-holdout-")
	if err != nil {
		return out, err
	}
	out = PopulationHoldoutReport{Protocol: protocol, Options: o, Directory: dir,
		Run: source.Status.Run, SourceState: state, Generations: n, Candidate: candidate.GetId(), Champion: champ.Population.Champion,
		LabelSource: labelMember, LabelSHA: labelSHA, Controls: [2]string{published.model.GetId(), other.GetId()}}
	if o.LabelBranchReport == "" {
		if err := objects.RegisterCheckpoint(ctx, candidate.GetPath(), candidate.GetId()); err != nil {
			return out, err
		}
		candidate, err = stagePolicyModel(ctx, dir, "champion", candidate, objects)
	} else {
		candidate, err = stageTransferModel(ctx, dir, "branch-candidate", candidate)
	}
	if err != nil {
		return out, err
	}
	published.model, err = stagePolicyModel(ctx, dir, "published-reference", published.model, published.objects)
	if err != nil {
		return out, err
	}
	other, err = stageTransferModel(ctx, dir, "confirmed-transfer", other)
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
	out.Device, err = runPopulationHoldout(ctx, o, source.Rules, hub, candidate, published.model, other, rivals, &out)
	if err != nil {
		return out, err
	}
	return out, writeJSON(filepath.Join(dir, "report.json"), out)
}

func selectLabelBranchCandidate(o PopulationHoldoutOptions, source manifest) (*PopulationLabelBranchCase, string, error) {
	data, err := os.ReadFile(o.LabelBranchReport)
	if err != nil {
		return nil, "", err
	}
	var b PopulationLabelBranchReport
	if err := json.Unmarshal(data, &b); err != nil {
		return nil, "", err
	}
	w, layers := source.Options.policyShape()
	if b.Protocol != "fixed-population-observation-label-branch-v1" || b.SourceRun != source.Status.Run ||
		b.Options.Seed == o.Seed || b.Options.Seed == o.SecondSeed || b.PolicyShape != policyArchitecture(w, layers) ||
		b.Steps != source.Options.policyStepBudget() || b.Batch != source.Options.TrainBatch {
		return nil, "", fmt.Errorf("incompatible label-branch dev report")
	}
	var selected *PopulationLabelBranchCase
	for i := range b.Cases {
		c := &b.Cases[i]
		if c.Generation < 2 || c.Generation > len(source.Status.History) || !curveDigest(c.OrderedObs) ||
			len(c.VsOriginal) != 4 || len(c.VsElite) != 4 || c.Policy.GetSeen() != c.Rows ||
			c.Policy.GetModel().GetHead() != "policy" || !curveDigest(c.Policy.GetModel().GetId()) ||
			!filepath.IsAbs(c.Policy.GetModel().GetPath()) ||
			c.Elite != source.Status.History[c.Generation-2].Policy.GetModel().GetId() {
			return nil, "", fmt.Errorf("invalid label-branch case")
		}
		g := source.Status.History[c.Generation-1]
		var matches bool
		for _, p := range g.Population.Candidates {
			m := p.Member
			if m.ID == c.Member && c.Rows == int64(m.StrategyRows) && c.Original == m.Policy.GetModel().GetId() &&
				c.NewTeacher == m.Advantage.GetModel().GetId() && c.OldTeacher == m.LabelTeacher.GetId() {
				matches = true
			}
		}
		if !matches {
			return nil, "", fmt.Errorf("label-branch case does not match its committed learner")
		}
		for j, s := range c.VsElite {
			if s.Seeds != b.Options.Blocks || c.VsOriginal[j].Seeds != b.Options.Blocks {
				return nil, "", fmt.Errorf("incomplete label-branch dev scores")
			}
		}
		if populationPromote(c.VsElite) && (selected == nil || populationArenaMean(c.VsElite) > populationArenaMean(selected.VsElite)) {
			selected = c
		}
	}
	if selected == nil {
		return nil, "", fmt.Errorf("no label-branch candidate passed the internal elite gate")
	}
	return selected, fmt.Sprintf("%x", sha256.Sum256(data)), nil
}

func runPopulationHoldout(ctx context.Context, o PopulationHoldoutOptions, rules poker.Rules, hub *neural.Hub,
	candidate, published, confirmed *wire.Model, rivals []learnedOpponent, out *PopulationHoldoutReport,
) (string, error) {
	device, stop, err := startAuditWorker(ctx, hub, o.Python, o.Device, 3+len(rivals))
	if err != nil {
		return "", err
	}
	defer stop()
	b := neural.NewBatcher(ctx, auditBatchConfig(), hub.Infer)
	defer b.Close()
	lineups := advantageAuditLineups(b, rivals)
	for i, model := range []*wire.Model{published, confirmed} {
		cfg := o.PolicyScaleOptions
		cfg.Seed = [2]uint64{o.Seed, o.SecondSeed}[i]
		scores, err := evaluateFrozenPair(ctx, rules, cfg, b, lineups, candidate, model, 878, o.Blocks)
		if err != nil {
			return device, err
		}
		log.Printf("population holdout %.12s vs %.12s: %+.2f pp", candidate.GetId(), model.GetId(), populationArenaMean(scores))
		if i == 0 {
			out.VsPublished = scores
			out.Device = device
			if err := writeJSON(filepath.Join(out.Directory, "published-comparison.json"), out); err != nil {
				return device, err
			}
		} else {
			out.VsConfirmed = scores
		}
	}
	return device, nil
}

func loadStoppedPopulation(ctx context.Context, path string) (manifest, string, *objectstore.Store, error) {
	var m manifest
	data, err := os.ReadFile(path)
	if err != nil {
		return m, "", nil, err
	}
	if err := json.Unmarshal(data, &m); err != nil {
		return m, "", nil, err
	}
	if m.Schema != m.Rules.ObservationSchema() || !supervisedRunID.MatchString(m.Status.Run) {
		return m, "", nil, fmt.Errorf("invalid population manifest identity")
	}
	dsn := os.Getenv("POKERLAB_POSTGRES_DSN")
	if dsn == "" {
		return m, "", nil, fmt.Errorf("committed population holdout requires PostgreSQL")
	}
	s, err := ledger.Open(ctx, dsn)
	if err != nil {
		return m, "", nil, err
	}
	defer s.Close()
	if err := s.Own(ctx, m.Status.Run); err != nil {
		return m, "", nil, fmt.Errorf("the training run must be stopped before holdout: %w", err)
	}
	r, err := s.Load(ctx)
	if err != nil {
		return m, "", nil, err
	}
	if err := json.Unmarshal(r.Options, &m.Options); err != nil {
		return m, "", nil, err
	}
	if err := json.Unmarshal(r.Rules, &m.Rules); err != nil {
		return m, "", nil, err
	}
	if m.Options.PopulationSize == 0 || m.Options.ArtifactBucket == "" || r.Version != recoveryVersionFor(m.Options) ||
		m.Schema != m.Rules.ObservationSchema() || m.Options.ExactBlindClock != m.Rules.ExactBlindClock ||
		r.Iteration < 1 || r.Iteration > m.Options.Iterations {
		return m, "", nil, fmt.Errorf("stopped run has no compatible committed population generation")
	}
	records, err := s.Generations(ctx)
	if err != nil {
		return m, "", nil, err
	}
	if len(records) != r.Iteration {
		return m, "", nil, fmt.Errorf("population ledger has an inconsistent generation count")
	}
	objects, err := objectstore.Open(ctx, m.Status.Run, m.Options.ArtifactBucket, false)
	if err != nil {
		return m, "", nil, err
	}
	arts, err := s.Artifacts(ctx)
	if err != nil {
		return m, "", nil, err
	}
	load := runSetup{options: m.Options, rules: m.Rules, objects: objects, artifacts: make(map[string]ledger.Artifact)}
	for _, a := range arts {
		load.artifacts[a.Name] = a
	}
	if err := load.loadHistory(records); err != nil {
		return m, "", nil, err
	}
	m.Status.History = load.history
	return m, r.State, objects, nil
}

func readConfirmedTransfer(report, published string) (*wire.Model, error) {
	raw, err := os.ReadFile(report)
	if err != nil {
		return nil, err
	}
	var r PolicyTransferConfirmation
	if err := json.Unmarshal(raw, &r); err != nil {
		return nil, err
	}
	if r.Protocol != "frozen-policy-transfer-confirmation-v1" || !r.Passed || !populationPromote(r.Results) ||
		!curveDigest(r.Candidate) || r.Reference != published || !filepath.IsAbs(r.Directory) {
		return nil, fmt.Errorf("invalid confirmed transfer control")
	}
	return &wire.Model{Head: "policy", Id: r.Candidate, Path: filepath.Join(r.Directory, "selected-candidate.pt")}, nil
}
