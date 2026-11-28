package lab

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"math"
	"math/bits"
	"time"

	"pokerlab/internal/cfr"
	"pokerlab/internal/poker"
	"pokerlab/internal/traverse"
	"pokerlab/internal/wire"

	"google.golang.org/protobuf/proto"
)

const monitorTargetGap = 1e-6
const monitorMaxRegretRows = 192

// Both action-taking heads see the same Strategy holdout observations;
// sampled frequencies are from separate played trajectories, not tree edges.
type monitorActionSet [2][4]MonitorActionGroup

func monitorSlot(slot, toCall int) int {
	switch {
	case slot == 0:
		return 0
	case slot == 1 && toCall == 0:
		return 1
	case slot == 1:
		return 2
	default:
		return slot + 1
	}
}

func (s *monitorActionSet) add(players, street, toCall int, legal uint8, p cfr.Distribution) {
	g := &s[players-2][street]
	g.Decisions++
	for slot, mass := range p {
		if legal&(1<<slot) != 0 {
			i := monitorSlot(slot, toCall)
			g.Actions[i] += mass
			g.Opportunities[i]++
		}
	}
}

func (s *monitorActionSet) groups(source string) []MonitorActionGroup {
	var out []MonitorActionGroup
	for i, byStreet := range s {
		for j, g := range byStreet {
			if g.Decisions > 0 {
				g.Format, g.Street, g.Source = [2]string{"hu", "3max"}[i], monitorStreets[j], source
				out = append(out, g)
			}
		}
	}
	return out
}

func monitorBest(scores cfr.Distribution, legal uint8) (best int, gap float64) {
	best = -1
	hi, second := math.Inf(-1), math.Inf(-1)
	for i, v := range scores {
		if legal&(1<<i) == 0 {
			continue
		}
		if v > hi {
			best, hi, second = i, v, hi
		} else if v > second {
			second = v
		}
	}
	return best, hi - second
}

func monitorDecisionObservation(raw []byte) (players, street, toCall int, legal uint8, err error) {
	var ob wire.Observation
	if err := proto.Unmarshal(raw, &ob); err != nil {
		return 0, 0, 0, 0, err
	}
	if len(ob.Globals) != 32 || ob.Globals[0] < 0 || ob.Globals[0] > 3 || ob.Globals[1] < 2 || ob.Globals[1] > 3 ||
		ob.Globals[9] < 0 || ob.Legal == 0 || ob.Legal >= 1<<poker.ActionCount {
		return 0, 0, 0, 0, fmt.Errorf("invalid probe observation")
	}
	return int(ob.Globals[1]), int(ob.Globals[0]), int(ob.Globals[9]), uint8(ob.Legal), nil
}

func (r *run) monitorTable(models [poker.Seats]*wire.Model) cfr.Table {
	table := cfr.Table{cfr.Random, cfr.Random, cfr.Random}
	for i, m := range models {
		if m != nil {
			table[i] = cfr.Network(r.batcher, m)
		}
	}
	return table
}

func (r *run) collectModelObservations(ctx context.Context, it int, p *PopulationReport, parents []*PopulationMember, roster []*wire.Model) {
	// Extra inference is deliberately bounded separately from the training
	// budgets. Never change labels, teacher weights, arena decisions or fits.
	for slot, c := range p.Candidates {
		if ctx.Err() != nil {
			return
		}
		m := c.Member
		policy := ModelObservation{Line: m.Lineage, Head: "policy"}
		adv := ModelObservation{Line: m.Lineage, Head: "advantage"}
		probeCtx, cancel := context.WithTimeout(ctx, 30*time.Second)
		var err error
		if r.options.DirectAdvantage {
			var actions []MonitorActionGroup
			actions, err = r.monitorDirectActions(probeCtx, it, slot, m.playModel(), roster)
			adv.Actions = actions
		} else {
			err = r.monitorDecisionHeads(probeCtx, it, slot, m, roster, &policy, &adv)
			p.Monitoring = append(p.Monitoring, policy)
		}
		cancel()
		if err != nil {
			log.Printf("monitor G%d %s: decision probe unavailable: %v", it, m.Lineage, err)
		}
		probeCtx, cancel = context.WithTimeout(ctx, 20*time.Second)
		adv.Accuracy, err = r.monitorAdvantageAccuracy(probeCtx, it, slot, m, parents[slot], roster)
		cancel()
		if err != nil {
			log.Printf("monitor G%d %s: regret probe unavailable: %v", it, m.Lineage, err)
		}
		p.Monitoring = append(p.Monitoring, adv)
	}
}

func (r *run) monitorDirectActions(ctx context.Context, it, slot int, model *wire.Model, roster []*wire.Model) ([]MonitorActionGroup, error) {
	var expected, sampled monitorActionSet
	for i := range r.options.MonitorSampleRoots {
		root, _ := populationRoot(r.options.Seed, 9811, it, slot, i, model, roster)
		_, err := cfr.PlayObserved(ctx, poker.New(r.rules, root.seed), r.monitorTable(root.table),
			poker.Seed(root.seed, 9812), &cfr.Counters{}, func(a cfr.ObservedAction) {
				if a.Seat == root.seat {
					expected.add(a.Players, a.Street, a.ToCall, a.Legal, a.Probabilities)
					var p cfr.Distribution
					p[a.Slot] = 1
					sampled.add(a.Players, a.Street, a.ToCall, a.Legal, p)
				}
			})
		if err != nil {
			return nil, err
		}
	}
	return append(expected.groups("expected"), sampled.groups("sampled")...), nil
}

func (r *run) monitorDecisionHeads(ctx context.Context, it, slot int, m *PopulationMember, roster []*wire.Model,
	policy, adv *ModelObservation,
) error {
	var teachers []cfr.Snapshot
	for _, tp := range r.options.cohortTeachers(r.history, slot, m.Advantage.GetModel()) {
		teachers = append(teachers, cfr.Snapshot{Agent: cfr.Network(r.batcher, tp.model), Weight: tp.weight})
	}
	var expected [2]monitorActionSet
	quality := &monitorAccuracy{Metric: "teacher_action_top1", LossMetric: "policy_cross_entropy"}
	var crossEntropy float64
	heads := [2]*wire.Model{m.Policy.GetModel(), m.Advantage.GetModel()}
	roots := r.options.MonitorSampleRoots
	for i := range roots {
		root, _ := populationRoot(r.options.Seed, 9810, it, slot, i, nil, roster)
		err := cfr.VisitStrategyRoot(ctx, r.rules, root.seed, teachers, r.monitorTable(root.table), root.seat, &cfr.Counters{},
			func(d cfr.StrategyDecision) error {
				players, street, toCall, legal, err := monitorDecisionObservation(d.Observation)
				if err != nil {
					return err
				}
				for h, model := range heads {
					raw, err := r.batcher.Predict(ctx, model, d.Observation)
					if err != nil {
						return err
					}
					p := cfr.FromNetwork(raw, legal, h == 0)
					expected[h].add(players, street, toCall, legal, p)
					if h == 0 {
						quality.Observations++
						want, gap := monitorBest(d.Target, legal)
						predicted, _ := monitorBest(p, legal)
						if bits.OnesCount8(legal) > 1 && gap > monitorTargetGap {
							quality.Eligible++
							if predicted == want {
								quality.Correct++
							}
						}
						for slot, teacherMass := range d.Target {
							crossEntropy -= teacherMass * math.Log(max(p[slot], 1e-15))
						}
					}
				}
				return nil
			})
		if err != nil {
			return err
		}
	}
	if quality.Observations > 0 {
		loss := crossEntropy / float64(quality.Observations)
		quality.Loss, policy.Accuracy = &loss, quality
	}
	policy.Actions, adv.Actions = expected[0].groups("expected"), expected[1].groups("expected")
	for h, model := range heads {
		var sampled monitorActionSet
		for i := range roots {
			root, _ := populationRoot(r.options.Seed, 9811, it, slot, i, model, roster)
			_, err := cfr.PlayObserved(ctx, poker.New(r.rules, root.seed), r.monitorTable(root.table),
				poker.Seed(root.seed, 9812), &cfr.Counters{}, func(a cfr.ObservedAction) {
					if a.Seat == root.seat {
						var p cfr.Distribution
						p[a.Slot] = 1
						sampled.add(a.Players, a.Street, a.ToCall, a.Legal, p)
					}
				})
			if err != nil {
				return err
			}
		}
		x := [2]*ModelObservation{policy, adv}[h]
		x.Actions = append(x.Actions, sampled.groups("sampled")...)
	}
	return nil
}

func (r *run) monitorAdvantageAccuracy(ctx context.Context, it, slot int, member, parent *PopulationMember,
	roster []*wire.Model,
) (*monitorAccuracy, error) {
	raw, err := json.Marshal(r.rules)
	if err != nil {
		return nil, err
	}
	p := r.populationPlan(it, slot, 9813, populationTrainingModel(parent), roster, nil)
	p.exactBlindClock, p.wideRegretHands, p.matchedHandLeaf = r.rules.ExactBlindClock, true, r.options.MatchedHandLeaf
	if it > 1 {
		p.matchedRoster, p.matchedHeroPolicy = roster, parent.playModel()
	}
	j, models := p.job("monitor-regret", "regret", raw, it, 0, r.options.MonitorSampleRoots)
	var samples []cfr.Example
	rng := poker.RNG(poker.Seed(r.options.Seed, 9814, uint64(it), uint64(slot)))
	seen := 0
	_, err = traverse.ExecuteParallel(ctx, j, traverse.ApprovedPredictor(r.batcher, models), min(4, r.options.rootWorkers()), 0,
		func(e cfr.Example) error {
			seen++
			if len(samples) < monitorMaxRegretRows {
				samples = append(samples, e)
			} else if i := rng.IntN(seen); i < monitorMaxRegretRows {
				samples[i] = e
			}
			return nil
		})
	if err != nil {
		return nil, err
	}
	if len(samples) == 0 {
		return nil, nil
	}
	quality := &monitorAccuracy{Metric: "regret_action_top1", LossMetric: "regret_rmse"}
	type score struct {
		eligible, correct bool
		mse               float64
	}
	scores := make([]score, len(samples))
	err = cfr.Parallel(ctx, len(samples), min(16, r.options.Workers), func(ctx context.Context, i int) error {
		e := samples[i]
		_, _, _, legal, err := monitorDecisionObservation(e.Observation)
		if err != nil {
			return err
		}
		raw, err := r.batcher.Predict(ctx, member.Advantage.GetModel(), e.Observation)
		if err != nil {
			return err
		}
		var target, predicted cfr.Distribution
		for a := range target {
			target[a], predicted[a] = float64(e.Target[a]), float64(raw[a])
			if legal&(1<<a) != 0 {
				d := target[a] - predicted[a]
				scores[i].mse += d * d
			}
		}
		n := bits.OnesCount8(legal)
		scores[i].mse /= float64(n)
		best, gap := monitorBest(target, legal)
		got, _ := monitorBest(predicted, legal)
		scores[i].eligible = n > 1 && gap > monitorTargetGap
		scores[i].correct = got == best
		return nil
	})
	if err != nil {
		return nil, err
	}
	var mse float64
	for _, s := range scores {
		quality.Observations++
		mse += s.mse
		if s.eligible {
			quality.Eligible++
			if s.correct {
				quality.Correct++
			}
		}
	}
	rmse := math.Sqrt(mse / float64(len(scores)))
	quality.Loss = &rmse
	return quality, nil
}
