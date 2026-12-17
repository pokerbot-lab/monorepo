package cfr

import (
	"context"
	"fmt"
	"math"
	"math/bits"

	poker "github.com/pokerbot-lab/poker-core/game"
)

const (
	evidenceMinActions = 5
	evidenceThreshold  = 0.80
	evidenceSmoothing  = 16.0
	evidenceLogCap     = 1.25
)

var evidenceStyles = [...]string{"tight", "pushfold", "pressure"}
var evidencePrior = [4]float64{.5, .25, .125, .125} // uniform, tight, pushfold, pressure

type actionContext struct {
	players  int
	postflop bool
	legal    uint16
}

func evidenceContext(a ObservedAction) actionContext {
	return actionContext{a.Players, a.Street > 0, a.Legal}
}

type actionFrequency struct {
	rows  uint64
	slots [poker.ActionCount]uint64
}

type OpponentProfiles struct {
	counts [len(evidenceStyles)]map[actionContext]actionFrequency
	roots  int
	rows   [len(evidenceStyles)]uint64
}

type OpponentEvidenceInfo struct {
	Method           string            `json:"method"`
	CalibrationRoots int               `json:"calibration_roots_per_style"`
	CalibrationRows  map[string]uint64 `json:"calibration_rows"`
	MinActions       int               `json:"min_observed_actions"`
	Threshold        float64           `json:"pressure_family_threshold"`
	UniformPrior     float64           `json:"uniform_prior"`
	Smoothing        float64           `json:"uniform_pseudo_actions"`
	LogCap           float64           `json:"max_log_evidence_per_action"`
	MinBeforeHU      int               `json:"min_observed_actions_in_3max,omitempty"`
}

func (p *OpponentProfiles) Info() OpponentEvidenceInfo {
	out := OpponentEvidenceInfo{Method: "public-action-profile-v1", CalibrationRoots: p.roots,
		CalibrationRows: make(map[string]uint64), MinActions: evidenceMinActions, Threshold: evidenceThreshold,
		UniformPrior: evidencePrior[0], Smoothing: evidenceSmoothing, LogCap: evidenceLogCap}
	for i, style := range evidenceStyles {
		out.CalibrationRows[style] = p.rows[i]
	}
	return out
}

// FitOpponentProfiles uses separate sandbox deals and fits categorical
// action frequencies from observable events. Style labels are used only
// in this calibration, never provided to the evaluated agent.
func FitOpponentProfiles(ctx context.Context, rules poker.Rules, seed uint64, roots int) (*OpponentProfiles, error) {
	if roots < 1 || roots > 16384 {
		return nil, fmt.Errorf("invalid opponent calibration budget")
	}
	out := &OpponentProfiles{roots: roots}
	tight := Heuristic("tight")
	for i, style := range evidenceStyles {
		agent := Heuristic(style)
		out.counts[i] = make(map[actionContext]actionFrequency)
		for j := range roots {
			deal := poker.Seed(seed, uint64(i), uint64(j))
			hup := j%3 == 0
			var start poker.State
			n := poker.Seats
			if hup {
				n = 2
				stack := rules.StartingStack * (2 + (j/3)%3) / 2
				start = poker.NewHeadsUp(rules, deal, stack, min(3, len(rules.Levels)-1))
			} else {
				start = poker.New(rules, deal)
			}
			focal := (j / 2) % n
			table := Table{Random, Random, Random}
			table[(focal+1)%n] = tight
			table[focal] = agent
			rng := poker.RNG(poker.Seed(deal, 1))
			counts := &Counters{}
			s := start
			for !s.Terminal() && s.Players[focal].Finish == 0 {
				var err error
				s, err = actObserved(ctx, s, table, rng, counts, func(a ObservedAction) {
					if a.Seat != focal || bits.OnesCount16(a.Legal) < 2 {
						return
					}
					key := evidenceContext(a)
					x := out.counts[i][key]
					x.rows++
					x.slots[a.Slot]++
					out.counts[i][key] = x
					out.rows[i]++
				})
				if err != nil {
					return nil, err
				}
			}
		}
	}
	return out, nil
}

type seatEvidence struct {
	actions  uint64
	beforeHU uint64
	logOdds  [len(evidencePrior)]float64
}

type opponentEvidence struct {
	profiles    *OpponentProfiles
	minBeforeHU uint64
	bySeat      [poker.Seats]seatEvidence
}

func (g *opponentEvidence) observe(a ObservedAction) {
	k := bits.OnesCount16(a.Legal)
	if k < 2 {
		return // A forced action contains no evidence about style.
	}
	key := evidenceContext(a)
	info := false
	for _, p := range g.profiles.counts {
		info = info || p[key].rows >= uint64(evidenceSmoothing)
	}
	if !info {
		return
	}
	x := &g.bySeat[a.Seat]
	x.actions++
	if a.Players == 3 {
		x.beforeHU++
	}
	for i, p := range g.profiles.counts {
		f := p[key]
		ratio := (float64(f.slots[a.Slot])*float64(k) + evidenceSmoothing) / (float64(f.rows) + evidenceSmoothing)
		x.logOdds[i+1] += min(evidenceLogCap, max(-evidenceLogCap, math.Log(ratio)))
	}
}

func (g *opponentEvidence) accepts(opponent int) bool {
	x := g.bySeat[opponent]
	if x.actions < evidenceMinActions || x.beforeHU < g.minBeforeHU {
		return false
	}
	peak := math.Inf(-1)
	for i, prior := range evidencePrior {
		x.logOdds[i] += math.Log(prior)
		peak = max(peak, x.logOdds[i])
	}
	var all, family float64
	for i, l := range x.logOdds {
		p := math.Exp(l - peak)
		all += p
		if i >= 2 {
			family += p
		}
	}
	return family >= evidenceThreshold*all
}

func EvaluateObservedHUPatch(ctx context.Context, rules poker.Rules, seed uint64, roots, workers int,
	snapshots []Snapshot, student Agent, lineup Lineup, profiles *OpponentProfiles, minBeforeHU int,
) (TracePatchScore, error) {
	return evaluateObservedHUPatch(ctx, rules, seed, roots, workers, snapshots, student, nil, lineup, profiles, minBeforeHU)
}

// EvaluateObservedHUAgainstControl plays three arms on exactly the same
// seed blocks. The gate has no access to the control or opponent identity.
func EvaluateObservedHUAgainstControl(ctx context.Context, rules poker.Rules, seed uint64, roots, workers int,
	snapshots []Snapshot, student, control Agent, lineup Lineup, profiles *OpponentProfiles, minBeforeHU int,
) (TracePatchScore, error) {
	if control == nil {
		return TracePatchScore{}, fmt.Errorf("missing paired control")
	}
	return evaluateObservedHUPatch(ctx, rules, seed, roots, workers, snapshots, student, control, lineup, profiles, minBeforeHU)
}

func evaluateObservedHUPatch(ctx context.Context, rules poker.Rules, seed uint64, roots, workers int,
	snapshots []Snapshot, student, control Agent, lineup Lineup, profiles *OpponentProfiles, minBeforeHU int,
) (TracePatchScore, error) {
	if profiles == nil || minBeforeHU < 0 {
		return TracePatchScore{}, fmt.Errorf("missing opponent calibration or invalid transition minimum")
	}
	return evaluateTracePatch(ctx, rules, seed, roots, workers, snapshots, student, control, lineup, func() tracePatchHooks {
		gate := &opponentEvidence{profiles: profiles, minBeforeHU: uint64(minBeforeHU)}
		return tracePatchHooks{observe: gate.observe, allow: func(s poker.State) bool {
			if s.Active() != 2 || s.Street != 0 {
				return false
			}
			// Find the remaining opponent from public elimination status,
			// not the model or lineup that generated their play.
			for seat, p := range s.Players {
				if seat != s.Actor && p.Finish == 0 {
					return gate.accepts(seat)
				}
			}
			return false
		}}
	})
}
