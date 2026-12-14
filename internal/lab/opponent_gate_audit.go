package lab

import (
	"context"
	"fmt"
	"log"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
)

type OpponentGateAudit struct {
	Calibration cfr.OpponentEvidenceInfo `json:"calibration"`
	Lineups     []OpponentGateMatch      `json:"lineups"`
}

type OpponentGateMatch struct {
	Conditional   cfr.TracePatchScore  `json:"conditional"`
	Unconditional *cfr.TracePatchScore `json:"unconditional,omitempty"`
	HeldOutStyle  bool                 `json:"held_out_opponent_style"`
}

func blendOpponent(agent cfr.Agent, uniformShare float64) cfr.Agent {
	return func(ctx context.Context, s poker.State, obs []byte) (cfr.Distribution, error) {
		p, err := agent(ctx, s, obs)
		_, legal := s.Grid()
		u := cfr.Uniform(legal)
		for i := range p {
			p[i] = (1-uniformShare)*p[i] + uniformShare*u[i]
		}
		return p, err
	}
}

func tiltedUniform(calls, raises float64) cfr.Agent {
	return func(_ context.Context, s poker.State, _ []byte) (cfr.Distribution, error) {
		_, legal := s.Grid()
		p := cfr.Uniform(legal)
		p[1] *= calls
		var sum float64
		for i := range p {
			if i >= 2 {
				p[i] *= raises
			}
			sum += p[i]
		}
		for i := range p {
			p[i] /= sum
		}
		return p, nil
	}
}

func observedOpponentAudit(ctx context.Context, rules poker.Rules, seed uint64, roots, workers int,
	teachers []cfr.Snapshot, student cfr.Agent, transitionOnly bool,
) (OpponentGateAudit, error) {
	profiles, err := cfr.FitOpponentProfiles(ctx, rules, poker.Seed(seed, 766), 4096)
	if err != nil {
		return OpponentGateAudit{}, err
	}
	out := OpponentGateAudit{Calibration: profiles.Info()}
	lineups := cfr.Baselines()
	anchors := len(lineups)
	lineups = append(lineups,
		cfr.Lineup{Name: "tempered push/fold + pressure 3-max",
			Opponent: [2]cfr.Agent{blendOpponent(cfr.Heuristic("pushfold"), .25), blendOpponent(cfr.Heuristic("pressure"), .25)}},
		cfr.Lineup{Name: "raise-biased + call-biased 3-max",
			Opponent: [2]cfr.Agent{tiltedUniform(1, 1.7), tiltedUniform(2, 1)}},
	)
	if transitionOnly {
		out.Calibration.MinBeforeHU = 3
		tight := cfr.Heuristic("tight")
		lineups = append(lineups, cfr.Lineup{Name: "two tight 3-max", Opponent: [2]cfr.Agent{tight, tight}})
	}
	for i, lineup := range lineups {
		blockSeed := poker.Seed(seed, 767, uint64(i))
		conditional, err := cfr.EvaluateObservedHUPatch(ctx, rules, blockSeed, roots, workers, teachers, student, lineup,
			profiles, out.Calibration.MinBeforeHU)
		if err != nil {
			return out, fmt.Errorf("opponent-conditioned substitution / %s: %w", lineup.Name, err)
		}
		log.Printf("audit observed gate / %s: %+.2f pp, %d games reached", lineup.Name, conditional.Score.DeltaPct, conditional.PatchedGames)
		match := OpponentGateMatch{Conditional: conditional, HeldOutStyle: i >= anchors && i < anchors+2}
		if !transitionOnly {
			unconditional, err := cfr.EvaluateTracePatch(ctx, rules, blockSeed, roots, workers, teachers, student, lineup,
				func(s poker.State) bool { return s.Active() == 2 && s.Street == 0 })
			if err != nil {
				return out, fmt.Errorf("unconditional substitution / %s: %w", lineup.Name, err)
			}
			log.Printf("audit unrestricted HU preflop / %s: %+.2f pp", lineup.Name, unconditional.Score.DeltaPct)
			match.Unconditional = &unconditional
		}
		out.Lineups = append(out.Lineups, match)
	}
	return out, nil
}
