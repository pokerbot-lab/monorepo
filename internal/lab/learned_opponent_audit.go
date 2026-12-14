package lab

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"reflect"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/objectstore"
	"pokerlab/internal/wire"
)

const learnedCalibrationSeed = 903241 // Matches the prior transition audit.

type LearnedOpponent struct {
	Manifest     string `json:"manifest"`
	Run          string `json:"source_run"`
	TrainingSeed uint64 `json:"training_seed"`
	Generation   int    `json:"generation"`
	Checkpoint   string `json:"checkpoint"`
}

type LearnedOpponentMatch struct {
	Opponents [2]string           `json:"opponent_checkpoints"`
	Result    cfr.TracePatchScore `json:"result"`
}

type LearnedGateAudit struct {
	CalibrationSeed uint64                   `json:"calibration_seed"`
	Calibration     cfr.OpponentEvidenceInfo `json:"calibration"`
	Opponents       []LearnedOpponent        `json:"opponents"`
	Lineups         []LearnedOpponentMatch   `json:"lineups"`
}

type LearnedPolicyMatch struct {
	Opponents [2]string `json:"opponent_checkpoints"`
	Result    cfr.Score `json:"student_vs_control"`
}

type LearnedPolicyAudit struct {
	Opponents []LearnedOpponent    `json:"opponents"`
	Lineups   []LearnedPolicyMatch `json:"lineups"`
}

type learnedOpponent struct {
	LearnedOpponent
	model   *wire.Model
	objects *objectstore.Store
}

func readPolicyAuditManifest(path string) (manifest, error) {
	var m manifest
	data, err := os.ReadFile(path)
	if err != nil {
		return m, err
	}
	if err := json.Unmarshal(data, &m); err != nil {
		return m, err
	}
	if m.Schema != poker.ObservationVersion || m.Status.Stage != "complete" || !supervisedRunID.MatchString(m.Status.Run) {
		return m, fmt.Errorf("audit requires a completed source run with the current observation format")
	}
	return m, m.Rules.Validate()
}

func loadLearnedOpponents(ctx context.Context, source manifest, paths []string, other ...manifest) ([]learnedOpponent, error) {
	usedRuns := make(map[string]bool)
	usedSeeds := make(map[uint64]bool)
	usedIDs := make(map[string]bool)
	for _, m := range append([]manifest{source}, other...) {
		usedRuns[m.Status.Run], usedSeeds[m.Options.Seed] = true, true
		if m.Options.FrozenPrefix != nil {
			usedRuns[m.Options.FrozenPrefix.Source] = true
		}
		for _, g := range m.Status.History {
			usedIDs[g.Advantage.GetModel().GetId()] = true
			usedIDs[g.Policy.GetModel().GetId()] = true
			if g.League != nil {
				for _, roster := range [][]LeagueMember{g.League.Before, g.League.After} {
					for _, member := range roster {
						usedIDs[member.Model.GetId()] = true
					}
				}
			}
		}
	}
	var out []learnedOpponent
	for _, path := range paths {
		m, err := readPolicyAuditManifest(path)
		if err != nil {
			return nil, fmt.Errorf("read opponent manifest %s: %w", path, err)
		}
		if usedRuns[m.Status.Run] || usedSeeds[m.Options.Seed] {
			return nil, fmt.Errorf("opponent %s must use an independent run and training seed", m.Status.Run)
		}
		if !reflect.DeepEqual(m.Rules, source.Rules) {
			return nil, fmt.Errorf("opponent %s used different tournament rules", m.Status.Run)
		}
		if (m.Options.ArtifactBucket == "") != (source.Options.ArtifactBucket == "") {
			return nil, fmt.Errorf("learned opponent audit requires the same artifact transport for every run")
		}
		generation := len(m.Status.History)
		if generation == 0 || m.Status.History[generation-1].Iteration != generation {
			return nil, fmt.Errorf("opponent %s does not have a final published generation", m.Status.Run)
		}
		policy := m.Status.History[generation-1].Policy.GetModel()
		if policy.GetHead() != "policy" || usedIDs[policy.GetId()] {
			return nil, fmt.Errorf("opponent %s must have a distinct final Policy outside the source league", m.Status.Run)
		}
		objects, err := verifyBenchModels(ctx, m, []*wire.Model{policy})
		if err != nil {
			return nil, fmt.Errorf("opponent %s: %w", m.Status.Run, err)
		}
		out = append(out, learnedOpponent{LearnedOpponent: LearnedOpponent{Manifest: path, Run: m.Status.Run,
			TrainingSeed: m.Options.Seed, Generation: generation, Checkpoint: policy.Id}, model: policy, objects: objects})
		usedRuns[m.Status.Run], usedSeeds[m.Options.Seed], usedIDs[policy.Id] = true, true, true
	}
	return out, nil
}

type auditCheckpointSource struct {
	model   *wire.Model
	objects *objectstore.Store
}

func setPolicyAuditSources(hub *neural.Hub, source *objectstore.Store, models []*wire.Model, rivals []learnedOpponent,
	additional ...auditCheckpointSource,
) error {
	if source == nil {
		// Local checkpoints have already been checked and Python verifies
		// their digest again on load. All runs use the same transport.
		return nil
	}
	routes := make(map[string]*objectstore.Store, len(models)+len(rivals)+len(additional))
	for _, m := range models {
		routes[m.Path] = source
	}
	for _, rival := range rivals {
		additional = append(additional, auditCheckpointSource{rival.model, rival.objects})
	}
	for _, x := range additional {
		if routes[x.model.Path] != nil || x.objects == nil {
			return fmt.Errorf("conflicting frozen checkpoint source for %s", x.model.Path)
		}
		routes[x.model.Path] = x.objects
	}
	hub.SetCheckpointSource(func(ctx context.Context, ref string) (*wire.ArtifactLink, error) {
		store := routes[ref]
		if store == nil {
			return nil, fmt.Errorf("checkpoint does not belong to the verified audit sources")
		}
		return store.Download(ctx, ref)
	})
	return nil
}

type frozenLineup struct {
	cfr.Lineup
	opponents [2]string
}

func learnedLineups(b neural.Predictor, rivals []learnedOpponent) []frozenLineup {
	agents := [2]cfr.Agent{cfr.Network(b, rivals[0].model), cfr.Network(b, rivals[1].model)}
	var lineups []frozenLineup
	for _, pair := range [][2]int{{0, 0}, {0, 1}, {1, 1}} {
		a, d := rivals[pair[0]], rivals[pair[1]]
		lineups = append(lineups, frozenLineup{Lineup: cfr.Lineup{
			Name:     fmt.Sprintf("frozen seeds %d + %d 3-max", a.TrainingSeed, d.TrainingSeed),
			Opponent: [2]cfr.Agent{agents[pair[0]], agents[pair[1]]}},
			opponents: [2]string{a.Checkpoint, d.Checkpoint}})
	}
	return lineups
}

func auditLearnedPolicies(ctx context.Context, rules poker.Rules, seed uint64, roots, workers int,
	student, control cfr.Agent, b neural.Predictor, rivals []learnedOpponent,
) (LearnedPolicyAudit, error) {
	var out LearnedPolicyAudit
	if len(rivals) != 2 {
		return out, fmt.Errorf("two frozen opponents are required")
	}
	for _, r := range rivals {
		out.Opponents = append(out.Opponents, r.LearnedOpponent)
	}
	for k, lineup := range learnedLineups(b, rivals) {
		score, err := cfr.Evaluate(ctx, rules, poker.Seed(seed, 769, uint64(k)), roots, workers,
			&cfr.Counters{}, student, control, lineup.Lineup)
		if err != nil {
			return out, fmt.Errorf("learned policy audit / %s: %w", lineup.Name, err)
		}
		log.Printf("audit %s: student vs control %+.2f pp", lineup.Name, score.DeltaPct)
		out.Lineups = append(out.Lineups, LearnedPolicyMatch{Opponents: lineup.opponents, Result: score})
	}
	return out, nil
}

func auditLearnedOpponents(ctx context.Context, rules poker.Rules, seed uint64, roots, workers int,
	teachers []cfr.Snapshot, student, control cfr.Agent, b neural.Predictor, rivals []learnedOpponent,
) (LearnedGateAudit, error) {
	if len(rivals) != 2 {
		return LearnedGateAudit{}, fmt.Errorf("two frozen opponents are required")
	}
	profiles, err := cfr.FitOpponentProfiles(ctx, rules, poker.Seed(learnedCalibrationSeed, 766), 4096)
	if err != nil {
		return LearnedGateAudit{}, err
	}
	out := LearnedGateAudit{CalibrationSeed: learnedCalibrationSeed, Calibration: profiles.Info()}
	out.Calibration.MinBeforeHU = 3
	for _, r := range rivals {
		out.Opponents = append(out.Opponents, r.LearnedOpponent)
	}
	for k, lineup := range learnedLineups(b, rivals) {
		score, err := cfr.EvaluateObservedHUAgainstControl(ctx, rules, poker.Seed(seed, 769, uint64(k)),
			roots, workers, teachers, student, control, lineup.Lineup, profiles, out.Calibration.MinBeforeHU)
		if err != nil {
			return out, fmt.Errorf("learned gate audit / %s: %w", lineup.Name, err)
		}
		log.Printf("audit %s: gate vs student %+.2f pp, vs control %+.2f pp; %d games reached",
			lineup.Name, score.Score.DeltaPct, score.VsControl.DeltaPct, score.PatchedGames)
		out.Lineups = append(out.Lineups, LearnedOpponentMatch{Opponents: lineup.opponents, Result: score})
	}
	return out, nil
}
