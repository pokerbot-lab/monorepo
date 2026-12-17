package cfr

import (
	"context"
	"fmt"
	"math"

	poker "github.com/pokerbot-lab/poker-core/game"
	"google.golang.org/protobuf/proto"
)

type TraceDriver int

const (
	TeacherTrace TraceDriver = iota
	StudentTrace
)

type TraceDecision struct {
	Teacher, Student, Control Distribution
	Street, Players           int
	Legal                     uint16
	Opening, FacingBet        bool
	Supported                 bool
}

// VisitPairedTraces uses the same starts and action RNG seed for both
// drivers. A teacher driver samples one snapshot per tournament. For
// either driver, the target is the pre-action posterior teacher mixture
// given the focal player's own action history (including earlier hands).
func VisitPairedTraces(ctx context.Context, rules poker.Rules, seed uint64, roots, workers int,
	teachers []Snapshot, student, control Agent, lineup Lineup,
	visit func(root int, driver TraceDriver, decision TraceDecision),
) (Score, error) {
	if err := validateMixture(teachers); err != nil {
		return Score{}, err
	}
	if roots < 1 || workers < 1 || student == nil || control == nil || visit == nil {
		return Score{}, fmt.Errorf("invalid trajectory audit settings")
	}
	results := make([]pairedWins, roots)
	err := Parallel(ctx, roots, workers, func(ctx context.Context, i int) error {
		deal := poker.Seed(seed, 40, uint64(i))
		start, err := lineup.deal(rules, deal, i)
		if err != nil {
			return err
		}
		for seat := range lineup.placements() {
			table := lineup.table(seat, i)
			actions := poker.Seed(deal, 41, uint64(seat))
			teacher := sampleSnapshotIndex(poker.RNG(poker.Seed(deal, 42, uint64(seat))), teachers)
			for _, driver := range []TraceDriver{TeacherTrace, StudentTrace} {
				end, err := visitTrace(ctx, start, table, actions, seat, teacher, driver, teachers, student, control,
					func(d TraceDecision) { visit(i, driver, d) }, tracePatchHooks{})
				if err != nil {
					return err
				}
				if end.Winner() == seat {
					if driver == StudentTrace {
						results[i].candidate++
					} else {
						results[i].base++
					}
				}
			}
		}
		return nil
	})
	if err != nil {
		return Score{}, err
	}
	return summarizeArena(lineup, results), nil
}

func visitTrace(ctx context.Context, s poker.State, table Table, seed uint64, focal, teacher int,
	driver TraceDriver, snapshots []Snapshot, student, control Agent, visit func(TraceDecision), patch tracePatchHooks,
) (poker.State, error) {
	rng := poker.RNG(seed)
	var counts Counters
	logs := make([]float64, len(snapshots))
	rows := make([]Distribution, len(snapshots))
	for i, snapshot := range snapshots {
		logs[i] = math.Log(float64(snapshot.Weight))
	}
	for !s.Terminal() {
		if err := ctx.Err(); err != nil {
			return s, err
		}
		if s.Actor != focal {
			var err error
			s, err = actObserved(ctx, s, table, rng, &counts, patch.observe)
			if err != nil {
				return s, err
			}
			continue
		}
		o := s.Observation()
		obs, err := proto.Marshal(o)
		if err != nil {
			return s, err
		}
		for i, snapshot := range snapshots {
			rows[i], err = snapshot.Agent(ctx, s, obs)
			if err != nil {
				return s, err
			}
		}
		p, err := student(ctx, s, obs)
		if err != nil {
			return s, err
		}
		mix, supported := posteriorMixture(logs, rows)
		grid, legal := s.Grid()
		if visit != nil {
			b, err := control(ctx, s, obs)
			if err != nil {
				return s, err
			}
			visit(TraceDecision{Teacher: mix, Student: p, Control: b, Street: s.Street, Players: s.Active(),
				Legal: legal, Opening: s.Street == 0 && len(o.History) == 0, FacingBet: s.ToCall() > 0, Supported: supported})
		}

		if driver == TeacherTrace {
			p = rows[teacher]
		} else if patch.allow != nil && supported && patch.allow(s) {
			p = mix
		}
		slot := p.Sample(rng)
		if slot < 0 || legal&(1<<slot) == 0 {
			return s, fmt.Errorf("trajectory driver sampled an illegal action")
		}
		observeTraceAction(logs, rows, slot)
		s, err = s.Next(grid[slot])
		if err != nil {
			return s, err
		}
	}
	return s, nil
}

type TracePatchScore struct {
	Score            Score  `json:"patched_vs_student"`
	PatchedGames     int    `json:"games_with_substitution"`
	PatchedDecisions int    `json:"substitutions"`
	VsControl        *Score `json:"patched_vs_control,omitempty"`
	StudentVsControl *Score `json:"student_vs_control,omitempty"`
}

type tracePatchHooks struct {
	allow   func(poker.State) bool
	observe func(ObservedAction)
}

// EvaluateTracePatch tests targeted substitutions in live simulated
// trajectories, not a replay against fixed downstream state. The actual
// actions in each patched game update the mixture posterior.
func EvaluateTracePatch(ctx context.Context, rules poker.Rules, seed uint64, roots, workers int,
	snapshots []Snapshot, student Agent, lineup Lineup, eligible func(poker.State) bool,
) (TracePatchScore, error) {
	if eligible == nil {
		return TracePatchScore{}, fmt.Errorf("missing trajectory substitution predicate")
	}
	return evaluateTracePatch(ctx, rules, seed, roots, workers, snapshots, student, nil, lineup,
		func() tracePatchHooks { return tracePatchHooks{allow: eligible} })
}

func evaluateTracePatch(ctx context.Context, rules poker.Rules, seed uint64, roots, workers int,
	snapshots []Snapshot, student, control Agent, lineup Lineup, hooks func() tracePatchHooks,
) (TracePatchScore, error) {
	if err := validateMixture(snapshots); err != nil {
		return TracePatchScore{}, err
	}
	if roots < 1 || workers < 1 || student == nil {
		return TracePatchScore{}, fmt.Errorf("invalid trajectory substitution settings")
	}
	wins := make([]pairedWins, roots)
	var controlWins []int
	if control != nil {
		controlWins = make([]int, roots)
	}
	type coverage struct{ games, decisions int }
	covered := make([]coverage, roots)
	err := Parallel(ctx, roots, workers, func(ctx context.Context, i int) error {
		deal := poker.Seed(seed, 40, uint64(i))
		start, err := lineup.deal(rules, deal, i)
		if err != nil {
			return err
		}
		for seat := range lineup.placements() {
			table := lineup.table(seat, i)
			actionSeed := poker.Seed(deal, 41, uint64(seat))
			count := 0
			h := hooks()
			eligible := h.allow
			h.allow = func(s poker.State) bool {
				if eligible(s) {
					count++
					return true
				}
				return false
			}
			end, err := visitTrace(ctx, start, table, actionSeed, seat, 0, StudentTrace, snapshots, student, nil, nil, h)
			if err != nil {
				return err
			}
			if count > 0 {
				covered[i].decisions += count
				covered[i].games++
			}
			if end.Winner() == seat {
				wins[i].candidate++
			}
			table[seat] = student
			end, err = Play(ctx, start, table, actionSeed, &Counters{})
			if err != nil {
				return err
			}
			if end.Winner() == seat {
				wins[i].base++
			}
			if control != nil {
				table[seat] = control
				end, err = Play(ctx, start, table, actionSeed, &Counters{})
				if err != nil {
					return err
				}
				if end.Winner() == seat {
					controlWins[i]++
				}
			}
		}
		return nil
	})
	if err != nil {
		return TracePatchScore{}, err
	}
	out := TracePatchScore{Score: summarizeArena(lineup, wins)}
	for _, c := range covered {
		out.PatchedGames += c.games
		out.PatchedDecisions += c.decisions
	}
	if control != nil {
		paired := make([]pairedWins, roots)
		for i, w := range wins {
			paired[i] = pairedWins{w.candidate, controlWins[i]}
		}
		patched := summarizeArena(lineup, paired)
		out.VsControl = &patched
		for i, w := range wins {
			paired[i].candidate = w.base
		}
		unmodified := summarizeArena(lineup, paired)
		out.StudentVsControl = &unmodified
	}
	return out, nil
}

func posteriorMixture(logs []float64, rows []Distribution) (Distribution, bool) {
	var out Distribution
	peak := math.Inf(-1)
	for _, x := range logs {
		peak = max(peak, x)
	}
	if math.IsInf(peak, -1) {
		return out, false
	}
	var total float64
	for i, x := range logs {
		w := math.Exp(x - peak)
		total += w
		for a, p := range rows[i] {
			out[a] += w * p
		}
	}
	for a := range out {
		out[a] /= total
	}
	return out, true
}

func observeTraceAction(logs []float64, rows []Distribution, slot int) {
	for i := range logs {
		logs[i] += math.Log(rows[i][slot])
	}
}
