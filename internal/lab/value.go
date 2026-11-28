package lab

import (
	"context"
	"fmt"
	"log"
	"math"
	"math/bits"
	"time"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/poker"
	"pokerlab/internal/wire"
)

type ValueQuality struct {
	Boundaries      int                   `json:"boundaries"`
	ValueBrier      float64               `json:"value_brier"`
	ChipsBrier      float64               `json:"chip_share_brier"`
	DeltaCI95       *[2]float64           `json:"value_minus_chips_ci95,omitempty"`
	WinnerTop1      *float64              `json:"winner_top1,omitempty"`
	LogLoss         *float64              `json:"log_loss,omitempty"`
	ProbabilityBins []ValueProbabilityBin `json:"probability_bins,omitempty"`
}

type ValueProbabilityBin struct {
	Bin            int     `json:"bin"`
	Seats          int     `json:"seats"`
	ProbabilitySum float64 `json:"probability_sum"`
	Wins           int     `json:"wins"`
}

type ValueValidation struct {
	Tournaments int           `json:"tournaments"`
	Overall     ValueQuality  `json:"overall"`
	HeadsUp     *ValueQuality `json:"heads_up,omitempty"`
	ThreeMax    *ValueQuality `json:"three_max,omitempty"`
}

type CutoffRun struct {
	Seconds       float64 `json:"seconds"`
	ReachedRoots  int     `json:"reached_roots"`
	DecisionNodes uint64  `json:"decision_nodes"`
	Examples      uint64  `json:"regret_examples"`
	Cuts          uint64  `json:"continuation_leaves"`
	NeuralQueries uint64  `json:"neural_queries"`
}

type CutoffProbe struct {
	Roots          int       `json:"roots"`
	PairedRoots    int       `json:"paired_roots"`
	RootValueMAE   *float64  `json:"root_value_mae,omitempty"`
	RootValueShift *float64  `json:"value_minus_rollout_root_mean,omitempty"`
	Rollout        CutoffRun `json:"rollout"`
	Value          CutoffRun `json:"value"`
}

type ValueReport struct {
	Checkpoint   *wire.Trained   `json:"checkpoint"`
	ProfileID    string          `json:"profile_id"`
	Shards       []string        `json:"shards"`
	SetupSeconds float64         `json:"setup_seconds"`
	Validation   ValueValidation `json:"validation"`
	Probe        *CutoffProbe    `json:"cutoff_probe,omitempty"`
}

func (r *run) prepareValue(ctx context.Context, it int, teacher *wire.Model, table cfr.Table) (*ValueReport, error) {
	opt := r.options
	profileID := "uniform-legal-v1"
	if teacher != nil {
		profileID = teacher.Id
	}
	t0 := time.Now()
	shards, err := r.shards(ctx, it, "value-data", "value", opt.ValueRoots, datasetPlan{
		root: func(i int) rootPlan {
			seed := poker.Seed(opt.Seed, 200, uint64(it), uint64(i))
			return rootPlan{seed: seed, seat: -1, table: uniformTable(teacher)}
		},
	})
	if err != nil {
		return nil, err
	}
	trained, err := r.train(ctx, it, "value", profileID, shards)
	if err != nil {
		return nil, err
	}
	model, err := cfr.BindBoundaryModel(r.batcher, trained.Model, profileID)
	if err != nil {
		return nil, err
	}
	validation, err := r.validateValue(ctx, it, table, model)
	if err != nil {
		return nil, err
	}
	report := &ValueReport{Checkpoint: trained, ProfileID: profileID, Shards: shards,
		Validation: validation, SetupSeconds: time.Since(t0).Seconds()}
	log.Printf("Value holdout %d: %d boundaries; Brier %.5f vs chip share %.5f; setup %.3fs", it,
		validation.Overall.Boundaries, validation.Overall.ValueBrier, validation.Overall.ChipsBrier, report.SetupSeconds)
	if opt.ValueProbeRoots > 0 {
		report.Probe, err = r.probeCutoff(ctx, it, teacher, trained.Model, profileID)
		if err != nil {
			return nil, err
		}
	}
	return report, nil
}

type boundaryErrors struct {
	count       int
	model, chip float64
	correct     int
	logLoss     float64
	bins        [10]ValueProbabilityBin
}

func (b *boundaryErrors) recordValue(p [poker.Seats]float64, sample cfr.ValueSample) {
	winner := sample.Winner
	best := -1
	for i, prob := range p {
		if sample.Live&(1<<i) == 0 {
			continue
		}
		if best < 0 || prob > p[best] {
			best = i
		}
		bin := &b.bins[min(9, max(0, int(10*prob)))]
		bin.Seats++
		bin.ProbabilitySum += prob
		if i == winner {
			bin.Wins++
		}
	}
	if best == winner {
		b.correct++
	}
	b.logLoss -= math.Log(max(p[winner], 1e-15))
}

type tournamentErrors [poker.Seats + 1]boundaryErrors

func (r *run) validateValue(ctx context.Context, it int, table cfr.Table, model cfr.BoundaryModel) (ValueValidation, error) {
	return r.validateValueTables(ctx, it, func(i int) (uint64, cfr.Table) {
		return poker.Seed(r.options.Seed, 201, uint64(it), uint64(i)), table
	}, model)
}

func (r *run) validateValueTables(ctx context.Context, it int, root func(int) (uint64, cfr.Table), model cfr.BoundaryModel) (ValueValidation, error) {
	opt := r.options
	var counts cfr.Counters
	r.monitor.Stage(it, "value-validation", "On-policy held-out tournaments", "tournaments", opt.ValueValidationRoots, &counts)
	blocks := make([]tournamentErrors, opt.ValueValidationRoots)
	err := cfr.Parallel(ctx, len(blocks), opt.Workers, func(ctx context.Context, i int) error {
		seed, table := root(i)
		err := cfr.ValueRoot(ctx, r.rules, seed, table, &counts, func(sample cfr.ValueSample) error {
			p, err := model.Predict(ctx, sample.Boundary)
			if err != nil {
				return err
			}
			modelError, baseline := cfr.Brier(p, sample.Winner), cfr.Brier(sample.ChipShare, sample.Winner)
			for _, group := range [2]int{0, bits.OnesCount8(sample.Live)} {
				row := &blocks[i][group]
				row.count++
				row.model += modelError
				row.chip += baseline
				row.recordValue(p, sample)
			}
			return nil
		})
		counts.Roots.Add(1)
		return err
	})
	if err != nil {
		return ValueValidation{}, err
	}
	all := summarizeQuality(blocks, 0)
	if all == nil {
		return ValueValidation{}, fmt.Errorf("no continuation boundaries in Value validation; increase --value-validation-roots")
	}
	return ValueValidation{len(blocks), *all, summarizeQuality(blocks, 2), summarizeQuality(blocks, 3)}, nil
}

func summarizeQuality(blocks []tournamentErrors, group int) *ValueQuality {
	var q ValueQuality
	withBoundaries := 0
	var correct int
	var nll float64
	var bins [10]ValueProbabilityBin
	for _, b := range blocks {
		row := b[group]
		q.Boundaries += row.count
		q.ValueBrier += row.model
		q.ChipsBrier += row.chip
		correct += row.correct
		nll += row.logLoss
		for i, x := range row.bins {
			bins[i].Bin = i
			bins[i].Seats += x.Seats
			bins[i].ProbabilitySum += x.ProbabilitySum
			bins[i].Wins += x.Wins
		}
		if row.count > 0 {
			withBoundaries++
		}
	}
	if q.Boundaries == 0 {
		return nil
	}
	n := float64(q.Boundaries)
	q.ValueBrier /= n
	q.ChipsBrier /= n
	if slicesHaveValueBins(bins) {
		accuracy := float64(correct) / n
		nll /= n
		q.WinnerTop1, q.LogLoss, q.ProbabilityBins = &accuracy, &nll, bins[:]
	}
	if withBoundaries >= 2 {
		delta := q.ValueBrier - q.ChipsBrier
		var squares float64
		for _, b := range blocks {
			row := b[group]
			residual := row.model - row.chip - delta*float64(row.count)
			squares += residual * residual
		}
		// Cluster by complete tournaments, not independent rows.
		clusters := float64(len(blocks))
		half := 1.96 * math.Sqrt(squares*clusters/(clusters-1)) / n
		q.DeltaCI95 = &[2]float64{delta - half, delta + half}
	}
	return &q
}

func slicesHaveValueBins(bins [10]ValueProbabilityBin) bool {
	for _, b := range bins {
		if b.Seats != 0 {
			return true
		}
	}
	return false
}

func (r *run) probeCutoff(ctx context.Context, it int, teacher, value *wire.Model, profileID string) (*CutoffProbe, error) {
	opt := r.options
	results := make([][2]cfr.RootEstimate, opt.ValueProbeRoots)
	report := &CutoffProbe{Roots: opt.ValueProbeRoots}
	for j, mode := range []string{"rollout", "value"} {
		out, err := r.runCutoffProbe(ctx, it, mode, teacher, value, profileID, results, j)
		if err != nil {
			return nil, err
		}
		log.Printf("cutoff %s %d: %d roots reached, %d nodes, %d cuts, %d queries in %.3fs", mode, it,
			out.ReachedRoots, out.DecisionNodes, out.Cuts, out.NeuralQueries, out.Seconds)
		if j == 0 {
			report.Rollout = out
		} else {
			report.Value = out
		}
	}
	var absolute, shift float64
	for _, pair := range results {
		if pair[0].Reached && pair[1].Reached {
			delta := pair[1].Value - pair[0].Value
			absolute += math.Abs(delta)
			shift += delta
			report.PairedRoots++
		}
	}
	if report.PairedRoots > 0 {
		absolute /= float64(report.PairedRoots)
		shift /= float64(report.PairedRoots)
		report.RootValueMAE, report.RootValueShift = &absolute, &shift
	}
	return report, nil
}

func (r *run) runCutoffProbe(ctx context.Context, it int, mode string, teacher, value *wire.Model, profileID string,
	results [][2]cfr.RootEstimate, pass int,
) (CutoffRun, error) {
	var counts cfr.Counters
	r.monitor.Stage(it, "value-probe", mode, "roots", len(results), &counts)
	b := neural.NewBatcher(ctx, r.options.batcherConfig(), r.hub.Infer)
	defer b.Close()
	agent := cfr.Agent(cfr.Random)
	if teacher != nil {
		agent = cfr.Network(b, teacher)
	}
	table := cfr.Table{agent, agent, agent}
	var continuation cfr.Continuation
	if mode == "value" {
		m, err := cfr.BindBoundaryModel(b, value, profileID)
		if err != nil {
			return CutoffRun{}, err
		}
		continuation = m.Continuation
	}
	t0 := time.Now()
	err := cfr.Parallel(ctx, len(results), r.options.Workers, func(ctx context.Context, i int) error {
		seed := poker.Seed(r.options.Seed, 202, uint64(it), uint64(i))
		v, err := cfr.RegretRoot(ctx, r.rules, seed, i%poker.Seats, it, table, continuation, &counts, func(cfr.Example) error { return nil })
		results[i][pass] = v
		counts.Roots.Add(1)
		return err
	})
	out := CutoffRun{Seconds: time.Since(t0).Seconds(), DecisionNodes: counts.Nodes.Load(), Examples: counts.Examples.Load(),
		Cuts: counts.Cuts.Load(), NeuralQueries: b.Stats().Queries}
	for _, pair := range results {
		if pair[pass].Reached {
			out.ReachedRoots++
		}
	}
	return out, err
}
