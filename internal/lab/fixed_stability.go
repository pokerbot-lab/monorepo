package lab

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"log"
	"math"
	"math/bits"
	"os"
	"path/filepath"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/objectstore"
	"pokerlab/internal/wire"
)

type CohortStabilityOptions struct {
	PolicyScaleOptions
	Run               string  `json:"committed_run,omitempty"`
	Through           int     `json:"through_iteration,omitempty"`
	Roots             int     `json:"probe_roots"`
	Rollouts          int     `json:"reference_continuations_per_action"`
	MinGap            float64 `json:"min_reference_gap"`
	CompareRolloutRNG bool    `json:"compare_rollout_rng,omitempty"`
	LateProbeStrata   bool    `json:"target_late_probe_strata,omitempty"`
}

type CohortStabilityReport struct {
	Protocol       string                 `json:"protocol"`
	Options        CohortStabilityOptions `json:"options"`
	Source         string                 `json:"source_run"`
	Directory      string                 `json:"artifact_directory"`
	Device         string                 `json:"device,omitempty"`
	Reference      []FrozenTeacher        `json:"frozen_iteration_1_policies"`
	ObservationSHA string                 `json:"ordered_probe_observation_sha256"`
	ReachedRoots   int                    `json:"roots_with_decisions"`
	Attempted      [4]int                 `json:"attempted_roots_by_group"`
	VerifiedHeads  map[string]int         `json:"sha256_verified_checkpoints_by_head"`
	Points         []CohortStabilityPoint `json:"points"`
	RolloutNoise   *RolloutNoiseReport    `json:"rollout_noise_ab,omitempty"`
}

type CohortStabilityPoint struct {
	Iteration int                     `json:"iteration"`
	Models    []string                `json:"advantage_models_by_line"`
	Groups    [4]CohortStabilityGroup `json:"groups"`
	Lines     []CohortStabilityLine   `json:"lines"`
}

type CohortStabilityLine struct {
	Line   string                  `json:"lineage"`
	Groups [4]CohortStabilityGroup `json:"groups"`
}

type CohortStabilityGroup struct {
	Name                   string      `json:"group"`
	Attempted              int         `json:"attempted_roots"`
	Rows                   int         `json:"decisions_with_two_legal_actions"`
	Clear                  int         `json:"reference_gap_at_least_min"`
	SingleUnique           int         `json:"single_draw_unique_on_clear_reference"`
	SingleAgrees           int         `json:"single_draw_matches_reference"`
	ModelUnique            int         `json:"model_unique_on_clear_reference"`
	ModelAgrees            int         `json:"model_matches_reference"`
	ModelAgreesCI          *[2]float64 `json:"model_agreement_ci95,omitempty"`
	SplitClear             int         `json:"first_reference_split_gap_at_least_min"`
	SplitConfirms          int         `json:"second_split_has_same_unique_best_action"`
	SplitConfirmCI         *[2]float64 `json:"split_confirmation_ci95,omitempty"`
	ModelAgreesOnConfirmed int         `json:"model_matches_split_confirmed_action"`
	Previous               int         `json:"previous_and_current_unique_best_action"`
	SameAsPrev             int         `json:"same_best_as_previous_milestone"`
	SameAsPrevCI           *[2]float64 `json:"same_best_as_previous_milestone_ci95,omitempty"`
	Uniform                int         `json:"uniform_fallbacks"`
	GapMean                float64     `json:"mean_reference_gap_of_model_distribution"`
}

type cohortProbeRow struct {
	observation []byte
	line, group int
	mask        uint16
	reference   [poker.ActionCount]float32
	single      [poker.ActionCount]float32
	split       [2][poker.ActionCount]float32
	noise       rolloutNoiseRow
}

var cohortProbeGroups = [...]string{"3max/1–9", "3max/10+", "HU/1–9", "HU/10+"}

// AuditCohortStability probes all milestones on an identical held-out set.
// One preassigned group and one encountered decision per root. The
// reference varies future actions and new hands while holding the
// sampled current deal fixed. It is conditional, not an infoset solve.
func AuditCohortStability(ctx context.Context, o CohortStabilityOptions) (CohortStabilityReport, error) {
	var out CohortStabilityReport
	if (o.Manifest == "") == (o.Run == "") || (o.Run != "") != (o.Through > 0) || o.Through < 0 ||
		o.Directory == "" || o.Python == "" || o.Workers < 1 || o.Workers > 512 ||
		o.Roots < 4 || o.Roots > 4096 || o.Rollouts < 2 || o.Rollouts > 32 || !(o.MinGap > 0 && o.MinGap <= 1) ||
		o.Generation != 0 || len(o.Opponents) != 0 {
		return out, fmt.Errorf("invalid fixed cohort stability budget")
	}
	var source manifest
	var objects *objectstore.Store
	if o.Run != "" {
		setup, err := loadFixedPrefix(ctx, o.Run, o.Through)
		if err != nil {
			return out, err
		}
		source.Options, source.Rules = setup.options, setup.rules
		source.Status.Run, source.Status.History = o.Run, setup.history
		objects = setup.objects
	} else {
		var err error
		source, _, objects, err = loadStoppedPopulation(ctx, o.Manifest)
		if err != nil {
			return out, err
		}
	}
	if !source.Options.PopulationFixedLines || len(source.Status.History) < 2 || source.Options.Seed == o.Seed {
		return out, fmt.Errorf("stability requires at least two committed fixed cohort iterations and a fresh seed")
	}
	base, err := filepath.Abs(o.Directory)
	if err != nil {
		return out, err
	}
	if err := os.MkdirAll(base, 0755); err != nil {
		return out, err
	}
	dir, err := os.MkdirTemp(base, "cohort-stability-")
	if err != nil {
		return out, err
	}
	out = CohortStabilityReport{Protocol: "fixed-cohort-conditional-rollout-stability-v3", Options: o, Source: source.Status.Run, Directory: dir}
	for i := range o.Roots {
		out.Attempted[i%4]++
	}
	var committed []*wire.Model
	for _, g := range source.Status.History {
		for _, c := range g.Population.Candidates {
			m := c.Member
			committed = append(committed, m.Advantage.Model)
			if m.Policy != nil {
				committed = append(committed, m.Policy.Model)
			}
		}
	}
	if err := cfr.Parallel(ctx, len(committed), min(8, o.Workers), func(ctx context.Context, i int) error {
		m := committed[i]
		return objects.RegisterCheckpoint(ctx, m.GetPath(), m.GetId())
	}); err != nil {
		return out, err
	}
	out.VerifiedHeads = make(map[string]int, 3)
	for _, m := range committed {
		out.VerifiedHeads[m.Head]++
	}
	stage := func(m *wire.Model) (*wire.Model, error) {
		if o.Run != "" {
			return m, nil // The active audit sends approved signed links, not local files.
		}
		return stagePolicyModel(ctx, dir, m.GetHead()+"-"+m.GetId(), m, objects)
	}
	var roster []*wire.Model
	for _, c := range source.Status.History[0].Population.Candidates {
		m, err := stage(c.Member.playModel())
		if err != nil {
			return out, err
		}
		roster = append(roster, m)
		out.Reference = append(out.Reference, FrozenTeacher{m.Id, 1})
	}
	var points [][]*wire.Model
	for _, g := range source.Status.History {
		if !fixedMilestone(g.Iteration) {
			continue
		}
		p := CohortStabilityPoint{Iteration: g.Iteration}
		var models []*wire.Model
		for _, c := range g.Population.Candidates {
			m, err := stage(c.Member.Advantage.Model)
			if err != nil {
				return out, err
			}
			models = append(models, m)
			p.Models = append(p.Models, m.Id)
			p.Lines = append(p.Lines, CohortStabilityLine{Line: c.Member.Lineage})
		}
		out.Points, points = append(out.Points, p), append(points, models)
	}
	if err := writeJSON(filepath.Join(dir, "plan.json"), out); err != nil {
		return out, err
	}
	hub := neural.NewHub()
	if o.Run != "" {
		hub.SetCheckpointSource(objects.Download)
	}
	device, stop, err := startAuditWorker(ctx, hub, o.Python, o.Device, len(roster)+len(roster)*len(points))
	if err != nil {
		return out, err
	}
	defer stop()
	out.Device = device
	b := neural.NewBatcher(ctx, auditBatchConfig(), hub.Infer)
	defer b.Close()
	probes, reached, err := cohortProbes(ctx, o, source.Rules, b, roster)
	if err != nil {
		return out, err
	}
	out.ReachedRoots = reached
	if o.CompareRolloutRNG {
		out.RolloutNoise = summarizeRolloutNoise(probes)
	}
	h := sha256.New()
	var buf [8]byte
	for _, p := range probes {
		binary.LittleEndian.PutUint32(buf[:4], uint32(p.line))
		binary.LittleEndian.PutUint32(buf[4:], uint32(len(p.observation)))
		h.Write(buf[:])
		h.Write(p.observation)
	}
	out.ObservationSHA = fmt.Sprintf("%x", h.Sum(nil))
	var prev []int
	for i, models := range points {
		p := &out.Points[i]
		curr := make([]int, len(probes))
		values := make([]neural.Vector, len(probes))
		for j, name := range cohortProbeGroups {
			p.Groups[j].Name = name
			p.Groups[j].Attempted = out.Attempted[j]
			for k := range p.Lines {
				p.Lines[k].Groups[j].Name = name
			}
		}
		for j := range o.Roots {
			p.Lines[(j/4)%len(roster)].Groups[j%4].Attempted++
		}
		err := cfr.Parallel(ctx, len(probes), o.Workers, func(ctx context.Context, j int) error {
			row := probes[j]
			v, err := b.Predict(ctx, models[row.line], row.observation)
			if err == nil {
				curr[j], _ = probeUniqueBest(v, row.mask)
				values[j] = v
			}
			return err
		})
		if err != nil {
			return out, err
		}
		for j, row := range probes {
			previous := -1
			if prev != nil {
				previous = prev[j]
			}
			p.Groups[row.group].add(row, values[j], curr[j], previous, o.MinGap)
			p.Lines[row.line].Groups[row.group].add(row, values[j], curr[j], previous, o.MinGap)
		}
		for j := range p.Groups {
			p.Groups[j].finish()
			for k := range p.Lines {
				p.Lines[k].Groups[j].finish()
			}
		}
		prev = curr
		log.Printf("fixed cohort stability iteration %d: %d probe observations, %d roots with decisions", p.Iteration, len(probes), reached)
	}
	return out, writeJSON(filepath.Join(dir, "report.json"), out)
}

func (g *CohortStabilityGroup) add(row cohortProbeRow, v neural.Vector, current, previous int, minGap float64) {
	g.Rows++
	best, gap := probeBest(row.reference, row.mask)
	var positive, value float64
	for a, q := range cfr.FromNetwork(v, row.mask, false) {
		if row.mask&(1<<a) != 0 {
			positive += max(0, float64(v[a]))
			value += q * float64(row.reference[a])
		}
	}
	if positive == 0 {
		g.Uniform++
	}
	g.GapMean += float64(row.reference[best]) - value
	if gap >= minGap {
		g.Clear++
		if old, _ := probeUniqueBest(row.single, row.mask); old >= 0 {
			g.SingleUnique++
			if old == best {
				g.SingleAgrees++
			}
		}
		if current >= 0 {
			g.ModelUnique++
			if current == best {
				g.ModelAgrees++
			}
		}
	}
	if first, gap := probeBest(row.split[0], row.mask); gap >= minGap {
		g.SplitClear++
		if second, _ := probeUniqueBest(row.split[1], row.mask); first == second {
			g.SplitConfirms++
			if current == first {
				g.ModelAgreesOnConfirmed++
			}
		}
	}
	if previous >= 0 && current >= 0 {
		g.Previous++
		if previous == current {
			g.SameAsPrev++
		}
	}
}

func (g *CohortStabilityGroup) finish() {
	if g.Rows > 0 {
		g.GapMean /= float64(g.Rows)
	}
	g.ModelAgreesCI = cohortWilson95(g.ModelAgrees, g.Clear)
	g.SplitConfirmCI = cohortWilson95(g.SplitConfirms, g.SplitClear)
	g.SameAsPrevCI = cohortWilson95(g.SameAsPrev, g.Previous)
}

// Descriptive marginal intervals over reached roots, not tests over the
// population or an adjustment for multiple groups/milestones.
func cohortWilson95(matches, roots int) *[2]float64 {
	if roots == 0 {
		return nil
	}
	const z = 1.959963984540054
	n, p := float64(roots), float64(matches)/float64(roots)
	d := 1 + z*z/n
	center := (p + z*z/(2*n)) / d
	half := z * math.Sqrt(p*(1-p)/n+z*z/(4*n*n)) / d
	return &[2]float64{max(0, center-half), min(1, center+half)}
}

func probeUniqueBest(v neural.Vector, mask uint16) (int, float64) {
	best, gap := probeBest(v, mask)
	if gap <= 0 {
		return -1, gap
	}
	return best, gap
}

func probeBest(v [poker.ActionCount]float32, mask uint16) (int, float64) {
	best, a, b := -1, math.Inf(-1), math.Inf(-1)
	for i, x := range v {
		if mask&(1<<i) != 0 {
			score := float64(x)
			if score > a {
				best, a, b = i, score, a
			} else if score > b {
				b = score
			}
		}
	}
	return best, a - b
}

func cohortProbes(ctx context.Context, o CohortStabilityOptions, rules poker.Rules, b neural.Predictor,
	roster []*wire.Model,
) ([]cohortProbeRow, int, error) {
	bank := make([]*cohortProbeRow, o.Roots)
	err := cfr.Parallel(ctx, o.Roots, o.Workers, func(ctx context.Context, i int) error {
		line, group := (i/4)%len(roster), i%4
		root, _ := populationRoot(o.Seed, 882, 1, line, i, roster[line], roster)
		var table cfr.Table
		for seat, model := range root.table {
			table[seat] = cfr.Network(b, model)
		}
		var start poker.State
		target := 0
		if o.LateProbeStrata && (group == 1 || group == 3) {
			mode := cfr.LateThreeMax
			if group == 3 {
				mode = cfr.LateHeadsUp
			}
			var reached bool
			var err error
			start, target, reached, err = cfr.LateRegretStart(ctx, rules, root.seed, root.seat, mode, &cfr.Counters{})
			if err != nil || !reached {
				return err
			}
		} else {
			start = poker.New(rules, root.seed)
		}
		end, err := cfr.PlayUntil(ctx, start, table, poker.Seed(root.seed, 0), &cfr.Counters{}, func(s poker.State) bool {
			if target != 0 && s.Hand != target {
				return true // No focal decision in the presampled target hand.
			}
			if s.Actor != root.seat || cohortProbeGroup(s) != group {
				return false
			}
			_, legal := s.Grid()
			return bits.OnesCount16(legal) >= 2
		})
		if err != nil {
			return err
		}
		if end.Terminal() || target != 0 && end.Hand != target {
			return nil
		}
		ob, err := cfr.Observation(end)
		if err != nil {
			return err
		}
		grid, mask := end.Grid()
		row := &cohortProbeRow{observation: ob, line: line, group: group, mask: mask}
		first := o.Rollouts / 2
		var shared, separate [32]uint8
		var sharedCounts, separateCounts cfr.Counters
		finish := func(s poker.State) bool { return s.Players[root.seat].Finish != 0 }
		for a, action := range grid {
			if mask&(1<<a) == 0 {
				continue
			}
			for j := 0; j <= o.Rollouts; j++ {
				draw := poker.Seed(root.seed, 883, uint64(j))
				// Common draws for sibling actions, independent draws
				// between replicates. The lone draw is held out of ref.
				next, err := end.ForkFutureDeals(poker.Seed(draw, 0)).Next(action)
				if err != nil {
					return err
				}
				counts := &cfr.Counters{}
				compare := o.CompareRolloutRNG && j < o.Rollouts
				if compare {
					counts = &sharedCounts
				}
				result, err := cfr.PlayUntil(ctx, next, table, poker.Seed(draw, 1), counts, finish)
				if err != nil {
					return err
				}
				if compare {
					// Freeze identical future cards and policies in both arms.
					// Only the action stream differs, and the extra held-out
					// one-draw probe is excluded from both budgets.
					control, err := cfr.PlayUntil(ctx, next, table, poker.Seed(draw, 1, uint64(a)), &separateCounts, finish)
					if err != nil {
						return err
					}
					if result.Winner() == root.seat {
						shared[j] |= 1 << a
					}
					if control.Winner() == root.seat {
						separate[j] |= 1 << a
					}
				}
				if result.Winner() == root.seat {
					if j == o.Rollouts {
						row.single[a] = 1
					} else {
						row.reference[a]++
						if j < first {
							row.split[0][a]++
						} else {
							row.split[1][a]++
						}
					}
				}
			}
			row.reference[a] /= float32(o.Rollouts)
			row.split[0][a] /= float32(first)
			row.split[1][a] /= float32(o.Rollouts - first)
		}
		if o.CompareRolloutRNG {
			row.noise = rolloutNoiseRow{shared: meanSiblingVariance(shared[:o.Rollouts], mask),
				separate:    meanSiblingVariance(separate[:o.Rollouts], mask),
				sharedNodes: sharedCounts.Nodes.Load(), separateNodes: separateCounts.Nodes.Load(),
				drawsPerArm: o.Rollouts * bits.OnesCount16(mask)}
		}
		bank[i] = row
		return nil
	})
	if err != nil {
		return nil, 0, err
	}
	var rows []cohortProbeRow
	var reached int
	for _, v := range bank {
		if v != nil {
			reached++
			rows = append(rows, *v)
		}
	}
	if len(rows) == 0 {
		return nil, 0, fmt.Errorf("no comparable cohort probe observations")
	}
	return rows, reached, nil
}

func cohortProbeGroup(s poker.State) int {
	var x int
	if s.Active() == 2 {
		x += 2
	}
	if s.Hand >= 10 {
		x++
	}
	return x
}
