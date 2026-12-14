package lab

import (
	"context"
	"fmt"
	"log"
	"reflect"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"
	"google.golang.org/grpc"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/wire"
)

const auditBatchWait = time.Millisecond

func auditBatchConfig() neural.Config {
	return neural.Config{BatchSize: 2048, QueueSize: 2048, MaxWait: auditBatchWait, CacheBytes: 256 << 20}
}

type PolicyAuditOptions struct {
	Manifest          string   `json:"manifest"`
	ControlManifest   string   `json:"control_manifest,omitempty"`
	Generation        int      `json:"generation"`
	Control           int      `json:"control"`
	Python            string   `json:"python"`
	Device            string   `json:"device"`
	Seeds             int      `json:"seeds"`
	Workers           int      `json:"workers"`
	Seed              uint64   `json:"seed"`
	TrajectoryRoots   int      `json:"trajectory_roots,omitempty"`
	TrajectoryPatch   string   `json:"trajectory_patch,omitempty"`
	OpponentManifests []string `json:"opponent_manifests,omitempty"`
	MatchedStages     bool     `json:"matched_stages,omitempty"`
	TeacherAdmission  bool     `json:"teacher_admission_diagnostic,omitempty"`
	StudentOnly       bool     `json:"student_only,omitempty"`
}

type PolicyAuditArm struct {
	Name    string      `json:"name"`
	Results []cfr.Score `json:"results"`
}

type PolicyAuditReport struct {
	Run           string                 `json:"source_run"`
	Device        string                 `json:"device"`
	Options       PolicyAuditOptions     `json:"options"`
	Control       string                 `json:"control_checkpoint"`
	Student       string                 `json:"student_checkpoint"`
	Arms          []PolicyAuditArm       `json:"arms"`
	Openings      []PolicyOpening        `json:"opening_action_probes"`
	Trajectories  *TrajectoryAudit       `json:"trajectory_audit,omitempty"`
	Substitutions []cfr.TracePatchScore  `json:"trajectory_substitutions,omitempty"`
	OpponentGate  *OpponentGateAudit     `json:"opponent_gate_audit,omitempty"`
	LearnedGate   *LearnedGateAudit      `json:"learned_gate_audit,omitempty"`
	Learned       *LearnedPolicyAudit    `json:"learned_policy_audit,omitempty"`
	Stages        *MatchedStageAudit     `json:"matched_stage_audit,omitempty"`
	Admission     *TeacherAdmissionAudit `json:"teacher_admission_audit,omitempty"`
}

type TeacherAdmissionAudit struct {
	GateApplied     bool            `json:"gate_applied"`
	TeacherAdmitted bool            `json:"teacher_admitted"`
	Prior           []FrozenTeacher `json:"prior_teachers"`
	LatestVsPrior   []cfr.Score     `json:"latest_teacher_vs_prior_mixture"`
	MixVsPrior      []cfr.Score     `json:"proposed_mixture_vs_prior_mixture"`
}

type PolicyOpening struct {
	Checkpoint string  `json:"checkpoint"`
	Head       string  `json:"head"`
	Hands      int     `json:"hands_with_legal_fold"`
	FoldMass   float64 `json:"mean_fold_probability"`
}

func policyOpening(ctx context.Context, rules poker.Rules, seed uint64, workers int, b neural.Predictor,
	m *wire.Model,
) (PolicyOpening, error) {
	const hands = 512
	a := cfr.Network(b, m)
	masses := make([]float64, hands)
	available := make([]bool, hands)
	err := cfr.Parallel(ctx, hands, workers, func(ctx context.Context, i int) error {
		s := poker.New(rules, poker.Seed(seed, 762, uint64(i)))
		_, mask := s.Grid()
		if mask&1 == 0 {
			return nil
		}
		p, err := a(ctx, s, nil)
		available[i], masses[i] = true, p[0]
		return err
	})
	out := PolicyOpening{Checkpoint: m.Id, Head: m.Head}
	for i, fold := range masses {
		if available[i] {
			out.Hands++
			out.FoldMass += fold
		}
	}
	if out.Hands > 0 {
		out.FoldMass /= float64(out.Hands)
	}
	return out, err
}

func AuditPolicy(ctx context.Context, o PolicyAuditOptions) (PolicyAuditReport, error) {
	var report PolicyAuditReport
	if o.Manifest == "" || o.Python == "" || o.Workers < 1 || o.Workers > 1024 || o.Seeds < 2 || o.Seeds > 100000 ||
		o.TrajectoryRoots < 0 || o.TrajectoryRoots > 8192 {
		return report, fmt.Errorf("invalid audit settings")
	}
	if o.MatchedStages && (o.ControlManifest == "" || o.TrajectoryRoots != 0 || o.TrajectoryPatch != "" || o.Seeds > 8192) {
		return report, fmt.Errorf("matched stages require an external control, no trajectory overrides and at most 8192 blocks")
	}
	if o.TeacherAdmission && (o.MatchedStages || o.ControlManifest != "" || len(o.OpponentManifests) != 0 ||
		o.TrajectoryRoots != 0 || o.TrajectoryPatch != "" || o.Seeds > 8192) {
		return report, fmt.Errorf("teacher admission diagnostic compares only the frozen teacher histories and uses at most 8192 blocks")
	}
	if o.StudentOnly && (o.TeacherAdmission || o.MatchedStages || o.TrajectoryRoots != 0 || o.TrajectoryPatch != "") {
		return report, fmt.Errorf("student-only audit cannot be combined with teacher or trajectory analysis")
	}
	var patch func(poker.State) bool
	transition := o.TrajectoryPatch == "hu-preflop-transition"
	observed := o.TrajectoryPatch == "hu-preflop-observed" || transition
	if len(o.OpponentManifests) != 0 && (len(o.OpponentManifests) != 2 ||
		o.TrajectoryPatch != "" && !transition || o.TrajectoryRoots != 0) {
		return report, fmt.Errorf("learned opponent audit requires exactly two opponent manifests, no trajectory roots and an optional hu-preflop-transition")
	}
	switch o.TrajectoryPatch {
	case "", "hu-preflop-observed", "hu-preflop-transition":
	case "hu-postflop":
		patch = func(s poker.State) bool { return s.Active() == 2 && s.Street > 0 }
	case "hu-preflop":
		patch = func(s poker.State) bool { return s.Active() == 2 && s.Street == 0 }
	case "3max-postflop":
		patch = func(s poker.State) bool { return s.Active() == 3 && s.Street > 0 }
	default:
		return report, fmt.Errorf("unknown trajectory substitution %q", o.TrajectoryPatch)
	}
	if (patch != nil || observed) && o.Seeds > 8192 {
		return report, fmt.Errorf("trajectory substitution is capped at 8192 seed blocks")
	}
	source, err := readPolicyAuditManifest(o.Manifest)
	if err != nil {
		return report, err
	}
	if source.Options.PopulationSize > 0 && !o.StudentOnly {
		return report, fmt.Errorf("use --student-only to audit a population champion")
	}
	history := source.Status.History
	if o.Generation == 0 {
		o.Generation = len(history)
	}
	if o.Generation < 1 || o.Generation > len(history) || o.Generation > 64 {
		return report, fmt.Errorf("choose a published candidate generation up to 64")
	}
	candidate := history[o.Generation-1].Policy.GetModel()
	if candidate.GetHead() != "policy" {
		return report, fmt.Errorf("audit requires a published candidate Policy checkpoint")
	}
	selected, err := resolveAuditControl(ctx, source, &o)
	if err != nil {
		return report, err
	}
	if o.MatchedStages {
		return auditMatchedStages(ctx, o, source, candidate, selected)
	}
	control := selected.model
	sourceModels := []*wire.Model{candidate}
	var other []manifest
	var external []auditCheckpointSource
	if selected.source == nil {
		sourceModels = append(sourceModels, control)
	} else {
		other = append(other, *selected.source)
		external = append(external, selected.auditCheckpointSource)
	}
	models := []*wire.Model{candidate, control}
	if !o.StudentOnly {
		for i, g := range history[:o.Generation] {
			m := g.Advantage.GetModel()
			if g.Iteration != i+1 || m.GetHead() != "advantage" {
				return report, fmt.Errorf("generation %d is missing its Advantage checkpoint", i+1)
			}
			models = append(models, m)
			sourceModels = append(sourceModels, m)
		}
	}
	objects, err := verifyBenchModels(ctx, source, sourceModels)
	if err != nil {
		return report, err
	}
	rivals, err := loadLearnedOpponents(ctx, source, o.OpponentManifests, other...)
	if err != nil {
		return report, err
	}
	hub := neural.NewHub()
	if err := setPolicyAuditSources(hub, objects, sourceModels, rivals, external...); err != nil {
		return report, err
	}
	b := neural.NewBatcher(ctx, neural.Config{BatchSize: 2048, QueueSize: 2048, MaxWait: auditBatchWait, CacheBytes: 256 << 20}, hub.Infer)
	defer b.Close()
	device, stop, err := startAuditWorker(ctx, hub, o.Python, o.Device, min(len(models)+len(rivals), 8))
	if err != nil {
		return report, err
	}
	defer stop()

	base := cfr.Network(b, control)
	report = PolicyAuditReport{Run: source.Status.Run, Device: device, Options: o, Control: control.Id, Student: candidate.Id}
	if o.StudentOnly {
		student := cfr.Network(b, candidate)
		anchors := PolicyAuditArm{Name: "student"}
		for i, l := range cfr.Baselines() {
			s, err := cfr.Evaluate(ctx, source.Rules, poker.Seed(o.Seed, 760, uint64(i)), o.Seeds, o.Workers,
				&cfr.Counters{}, student, base, l)
			if err != nil {
				return report, fmt.Errorf("audit student / %s: %w", l.Name, err)
			}
			log.Printf("audit student / %s: %+.2f pp", l.Name, s.DeltaPct)
			anchors.Results = append(anchors.Results, s)
		}
		report.Arms = []PolicyAuditArm{anchors}
		if len(rivals) != 0 {
			audit, err := auditLearnedPolicies(ctx, source.Rules, o.Seed, o.Seeds, o.Workers, student, base, b, rivals)
			if err != nil {
				return report, err
			}
			report.Learned = &audit
		}
		return report, nil
	}
	prior := []teacherPlan{{weight: 1}}
	for i, g := range history[:o.Generation-1] {
		if g.admitsTeacher() {
			prior = append(prior, teacherPlan{model: g.Advantage.GetModel(), weight: i + 2})
		}
	}
	teachers := bindTeachers(b, append(prior, teacherPlan{model: models[len(models)-1], weight: o.Generation + 1}))
	if o.TeacherAdmission {
		g := history[o.Generation-1]
		a := &TeacherAdmissionAudit{GateApplied: g.TeacherGate != nil, TeacherAdmitted: g.admitsTeacher()}
		for _, t := range prior {
			a.Prior = append(a.Prior, FrozenTeacher{checkpointName(t.model), t.weight})
		}
		old := teachers[:len(prior)]
		for i, l := range cfr.Baselines() {
			key := poker.Seed(o.Seed, 844, uint64(i))
			latest, err := cfr.EvaluateMixturePair(ctx, source.Rules, key, o.Seeds, o.Workers, &cfr.Counters{}, teachers[len(prior):], old, l)
			if err != nil {
				return report, err
			}
			mix, err := cfr.EvaluateMixturePair(ctx, source.Rules, key, o.Seeds, o.Workers, &cfr.Counters{}, teachers, old, l)
			if err != nil {
				return report, err
			}
			log.Printf("teacher admission / %s: last %+.2f pp, proposed mix %+.2f pp vs prior mix", l.Name, latest.DeltaPct, mix.DeltaPct)
			a.LatestVsPrior, a.MixVsPrior = append(a.LatestVsPrior, latest), append(a.MixVsPrior, mix)
		}
		report.Admission = a
		return report, nil
	}
	actual := teachers
	if !history[o.Generation-1].admitsTeacher() {
		actual = teachers[:len(teachers)-1]
	}
	student := cfr.Network(b, candidate)
	if len(rivals) != 0 {
		if !transition {
			audit, err := auditLearnedPolicies(ctx, source.Rules, o.Seed, o.Seeds, o.Workers, student, base, b, rivals)
			if err != nil {
				return report, err
			}
			report.Learned = &audit
			return report, nil
		}
		audit, err := auditLearnedOpponents(ctx, source.Rules, o.Seed, o.Seeds, o.Workers, actual, student, base, b, rivals)
		if err != nil {
			return report, err
		}
		report.LearnedGate = &audit
		return report, nil
	}
	for _, m := range models {
		x, err := policyOpening(ctx, source.Rules, o.Seed, o.Workers, b, m)
		if err != nil {
			return report, err
		}
		report.Openings = append(report.Openings, x)
	}
	type auditArm struct {
		name string
		mix  []cfr.Snapshot
	}
	arms := []auditArm{
		{"student", []cfr.Snapshot{{Agent: student, Weight: 1}}},
		{"latest_teacher", teachers[len(teachers)-1:]},
		{"teacher_mixture", teachers},
		{"prior_teacher_mixture", teachers[:len(teachers)-1]},
	}
	lineups := cfr.Baselines()
	if o.TrajectoryRoots > 0 {
		out := &TrajectoryAudit{Method: "paired-fold-raise-and-posterior-teachers:v1", TeacherCount: len(actual)}
		for i, lineup := range lineups {
			r, err := auditTrajectoryPair(ctx, source.Rules, poker.Seed(o.Seed, 764, uint64(i)),
				o.TrajectoryRoots, o.Workers, actual, student, base, lineup)
			if err != nil {
				return report, fmt.Errorf("trajectory audit / %s: %w", lineup.Name, err)
			}
			log.Printf("audit trajectories / %s: student vs teacher %+.2f pp", lineup.Name, r.Score.DeltaPct)
			out.Lineups = append(out.Lineups, r)
		}
		report.Trajectories = out
	}
	if patch != nil {
		for i, lineup := range lineups {
			r, err := cfr.EvaluateTracePatch(ctx, source.Rules, poker.Seed(o.Seed, 765, uint64(i)),
				o.Seeds, o.Workers, actual, student, lineup, patch)
			if err != nil {
				return report, fmt.Errorf("trajectory substitution / %s: %w", lineup.Name, err)
			}
			log.Printf("audit substitution / %s: %+.2f pp, %d games reached", lineup.Name, r.Score.DeltaPct, r.PatchedGames)
			report.Substitutions = append(report.Substitutions, r)
		}
	}
	if observed {
		r, err := observedOpponentAudit(ctx, source.Rules, o.Seed, o.Seeds, o.Workers, actual, student, transition)
		if err != nil {
			return report, err
		}
		report.OpponentGate = &r
	}
	for _, arm := range arms {
		result := PolicyAuditArm{Name: arm.name}
		for i, lineup := range lineups {
			s, err := cfr.EvaluateMixture(ctx, source.Rules, poker.Seed(o.Seed, 760, uint64(i)),
				o.Seeds, o.Workers, &cfr.Counters{}, arm.mix, base, lineup)
			if err != nil {
				return report, fmt.Errorf("%s / %s: %w", arm.name, lineup.Name, err)
			}
			result.Results = append(result.Results, s)
			log.Printf("audit %s / %s: %+.2f pp", arm.name, lineup.Name, s.DeltaPct)
		}
		report.Arms = append(report.Arms, result)
	}
	return report, nil
}

type policyAuditControl struct {
	auditCheckpointSource
	source *manifest
}

func resolveAuditControl(ctx context.Context, source manifest, o *PolicyAuditOptions) (policyAuditControl, error) {
	var chosen policyAuditControl
	m := source
	if o.ControlManifest == "" {
		if o.Control == 0 {
			o.Control = o.Generation - 1
		}
		if o.Control >= o.Generation {
			return chosen, fmt.Errorf("choose a control generation before the candidate in the same run")
		}
	} else {
		var err error
		m, err = readPolicyAuditManifest(o.ControlManifest)
		if err != nil {
			return chosen, fmt.Errorf("control manifest: %w", err)
		}
		if m.Status.Run == source.Status.Run || !reflect.DeepEqual(m.Rules, source.Rules) ||
			(m.Options.ArtifactBucket == "") != (source.Options.ArtifactBucket == "") {
			return chosen, fmt.Errorf("external control requires a different run with the same rules and artifact transport")
		}
		if o.Control == 0 {
			o.Control = len(m.Status.History)
		}
	}
	if o.Control < 1 || o.Control > len(m.Status.History) {
		return chosen, fmt.Errorf("choose a published control generation")
	}
	g := m.Status.History[o.Control-1]
	model := g.Policy.GetModel()
	if g.Iteration != o.Control || model.GetHead() != "policy" {
		return chosen, fmt.Errorf("audit requires a published control Policy checkpoint")
	}
	chosen.model = model
	if o.ControlManifest == "" {
		return chosen, nil
	}
	objects, err := verifyBenchModels(ctx, m, []*wire.Model{model})
	if err != nil {
		return chosen, fmt.Errorf("verify external control: %w", err)
	}
	chosen.objects, chosen.source = objects, &m
	return chosen, nil
}

func startAuditWorker(ctx context.Context, hub *neural.Hub, python, device string, resident int, flags ...string) (string, func(), error) {
	l, err := listenLocal("127.0.0.1:0")
	if err != nil {
		return "", nil, err
	}
	srv := grpc.NewServer(grpc.MaxRecvMsgSize(wireLimit), grpc.MaxSendMsgSize(wireLimit))
	wire.RegisterNeuralServer(srv, hub)
	go func() { _ = srv.Serve(l) }()
	workerCtx, cancel := context.WithCancel(ctx)
	args := []string{"-m", "neural_agent.worker", "--address", l.Addr().String(),
		"--device", device, "--threads", "2", "--resident", fmt.Sprint(resident)}
	proc := neuralCommand(workerCtx, python, append(args, flags...)...)
	proc.Stdout, proc.Stderr = log.Writer(), log.Writer()
	if err := proc.Start(); err != nil {
		cancel()
		srv.Stop()
		_ = l.Close()
		return "", nil, err
	}
	exited := make(chan error, 1)
	go func() { exited <- proc.Wait() }()
	stop := func() {
		cancel()
		srv.Stop()
		_ = l.Close()
		<-exited
	}
	ready, stopWait := context.WithTimeout(ctx, 30*time.Second)
	defer stopWait()
	wait := make(chan string, 1)
	go func() { name, _ := hub.Wait(ready); wait <- name }()
	select {
	case name := <-wait:
		if name != "" {
			return name, stop, nil
		}
		stop()
		return "", nil, fmt.Errorf("audit worker was not ready: %w", ready.Err())
	case err := <-exited:
		cancel()
		srv.Stop()
		_ = l.Close()
		return "", nil, fmt.Errorf("audit worker exited before readiness: %v", err)
	}
}
