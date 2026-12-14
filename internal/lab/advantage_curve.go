package lab

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"log"
	"math"
	"os"
	"path/filepath"
	"strings"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/wire"
)

var advantageCurveSteps = [...]int{256, 1024, 4096}

const advantageCurveSelectionDomain = 871
const advantageCurveWithinLargeDomain = 873

type AdvantageCurvePoint struct {
	Name         string               `json:"name"`
	Architecture PolicyArchitecture   `json:"architecture"`
	Pool         string               `json:"replay"`
	Capacity     int                  `json:"replay_capacity"`
	Steps        int                  `json:"steps"`
	Trace        *AdvantageCurveTrace `json:"trace,omitempty"`
	Selection    []cfr.Score          `json:"vs_small_original_256_on_selection,omitempty"`
}

type AdvantageCurveTrace struct {
	Steps                int     `json:"steps"`
	ModelPath            string  `json:"model_path"`
	SHA256               string  `json:"sha256"`
	TrainingLoss         float64 `json:"mean_training_loss"`
	Draws                int     `json:"draws"`
	DistinctRows         int     `json:"distinct_rows"`
	DistinctObservations int     `json:"distinct_observations"`
	OrderedPositions     string  `json:"ordered_positions_sha256"`
}

type AdvantageCurve struct {
	SelectionBlocks int                   `json:"selection_seed_blocks"`
	SelectionRule   string                `json:"selection_rule"`
	Points          []AdvantageCurvePoint `json:"points"`
	Selected        [2]string             `json:"selected_small_then_large"`
	LargeGain       []cfr.Score           `json:"selected_large_vs_original_large_256,omitempty"`
}

func AuditAdvantageCurve(ctx context.Context, o PolicyScaleOptions, selectionBlocks int) (AdvantageScaleReport, error) {
	if selectionBlocks < 2 || selectionBlocks > 8192 {
		return AdvantageScaleReport{}, fmt.Errorf("learning curve selection requires 2–8192 paired seed blocks")
	}
	return auditAdvantageSize(ctx, o, selectionBlocks)
}

func planAdvantageCurve(selection int, opt Options, seen int64) (*AdvantageCurve, error) {
	if opt.Steps != advantageCurveSteps[0] || opt.TrainBatch != 64 || int64(opt.Reservoir) >= seen || seen > 1_000_000 {
		return nil, fmt.Errorf("the curve needs the original 256-step, minibatch-64 recipe and a full corpus larger than its reservoir (at most 1,000,000 rows)")
	}
	c := &AdvantageCurve{SelectionBlocks: selection,
		SelectionRule: "largest mean paired win-rate delta against the published small reference, within each size; ties prefer original pool then fewer steps"}
	for i, arch := range []PolicyArchitecture{policyArchitecture(128, 3), policyArchitecture(256, 5)} {
		for j, capacity := range []int{opt.Reservoir, int(seen)} {
			name, pool := [2]string{"small", "large"}[i], [2]string{"original", "full"}[j]
			for _, steps := range advantageCurveSteps {
				c.Points = append(c.Points, AdvantageCurvePoint{
					Name: fmt.Sprintf("%s-%s-%04d", name, pool, steps), Architecture: arch, Pool: pool, Capacity: capacity, Steps: steps,
				})
			}
		}
	}
	return c, nil
}

func curveDigest(id string) bool {
	b, err := hex.DecodeString(id)
	return err == nil && len(b) == 32
}

func readAdvantageCurveTrace(ctx context.Context, path string, train *wire.Trained, batch int) ([]AdvantageCurveTrace, error) {
	stem := strings.TrimSuffix(path, ".pt")
	raw, err := os.ReadFile(stem + ".replay.json")
	if err != nil {
		return nil, err
	}
	var traces []AdvantageCurveTrace
	if err := json.Unmarshal(raw, &traces); err != nil {
		return nil, err
	}
	if len(traces) != len(advantageCurveSteps) {
		return nil, fmt.Errorf("curve replay report must contain every milestone")
	}
	var rows, observations int
	for i, tr := range traces {
		step := advantageCurveSteps[i]
		expected := path
		if i != len(traces)-1 {
			expected = fmt.Sprintf("%s.step-%04d.pt", stem, step)
		}
		if tr.ModelPath != expected || tr.Steps != step || tr.Draws != batch*step ||
			tr.DistinctRows < max(batch, rows) || tr.DistinctRows > min(int(train.GetExamples()), tr.Draws) ||
			tr.DistinctObservations < max(1, observations) || tr.DistinctObservations > tr.DistinctRows ||
			!curveDigest(tr.OrderedPositions) || !(tr.TrainingLoss >= 0 && tr.TrainingLoss < math.Inf(1)) {
			return nil, fmt.Errorf("invalid Advantage exposure at %d steps", step)
		}
		a, err := inspectArtifact(ctx, expected)
		if err != nil {
			return nil, err
		}
		if a.Digest != tr.SHA256 || i == len(traces)-1 &&
			(tr.SHA256 != train.GetModel().GetId() || tr.TrainingLoss != train.GetLoss()) {
			return nil, fmt.Errorf("curve artifact or training receipt mismatch at %d steps", step)
		}
		rows, observations = tr.DistinctRows, tr.DistinctObservations
	}
	return traces, nil
}

func identicalCurveExposure(a, b *AdvantageCurveTrace) bool {
	return a != nil && b != nil && a.Steps == b.Steps && a.Draws == b.Draws &&
		a.DistinctRows == b.DistinctRows && a.DistinctObservations == b.DistinctObservations &&
		a.OrderedPositions == b.OrderedPositions
}

func fitAndSelectAdvantageCurve(ctx context.Context, out *AdvantageScaleReport, rules poker.Rules, paths []string, seen int64,
	hub *neural.Hub, rivals []learnedOpponent,
) error {
	curve := out.Curve
	points := curve.Points
	trained := make([]*wire.Trained, len(points))
	for start := 0; start < len(points); start += len(advantageCurveSteps) {
		point := points[start+len(advantageCurveSteps)-1]
		path := filepath.Join(out.Directory, point.Name+".pt")
		job := advantageAuditJob(*out, point.Architecture, paths, path, point.Capacity, point.Steps)
		t := time.Now()
		last, err := verifiedLocalFit(ctx, hub, job, seen)
		if err != nil {
			return fmt.Errorf("%s: %w", point.Name, err)
		}
		trace, err := readAdvantageCurveTrace(ctx, path, last, out.BatchSize)
		if err != nil {
			return fmt.Errorf("%s: %w", point.Name, err)
		}
		for i := range trace {
			idx := start + i
			p := &points[idx]
			x := &trace[i]
			p.Trace = x
			summary := proto.CloneOf(last)
			summary.Model.Id, summary.Model.Path, summary.Loss = x.SHA256, x.ModelPath, x.TrainingLoss
			if i != len(trace)-1 {
				summary.CudaMemory = nil
			}
			trained[idx] = summary
			if idx == 0 && x.SHA256 != out.ReferenceAdvantage {
				return fmt.Errorf("curve did not reproduce the published 128×3 Advantage at 256 steps")
			}
			if idx >= len(points)/2 && !identicalCurveExposure(x, points[idx-len(points)/2].Trace) {
				return fmt.Errorf("%s did not receive the same ordered minibatches as the matched small fit", p.Name)
			}
			log.Printf("Advantage curve %s: %d/%d distinct replay rows, %d distinct observations, loss %.6f",
				p.Name, x.DistinctRows, x.Draws, x.DistinctObservations, x.TrainingLoss)
		}
		log.Printf("Advantage curve %s fit: %.1fs", point.Name, time.Since(t).Seconds())
	}
	if err := writeJSON(filepath.Join(out.Directory, "fits.json"), curve); err != nil {
		return err
	}

	b := neural.NewBatcher(ctx, auditBatchConfig(), hub.Infer)
	defer b.Close()
	lineups := advantageAuditLineups(b, rivals)
	original := trained[0].GetModel()
	for i := range points {
		p := &points[i]
		scores, err := evaluateFrozenPair(ctx, rules, out.Options, b, lineups, trained[i].GetModel(), original,
			advantageCurveSelectionDomain, curve.SelectionBlocks)
		if err != nil {
			return fmt.Errorf("selection %s: %w", p.Name, err)
		}
		p.Selection = scores
		log.Printf("Advantage curve selection %s: %+.2f pp", p.Name, populationArenaMean(scores))
	}
	for i := range out.Arms {
		half := len(points) / 2
		best := pickAdvantageCurvePoint(points[i*half : (i+1)*half])
		index := i*half + best
		curve.Selected[i] = points[index].Name
		out.Arms[i].Advantage = trained[index]
	}
	return writeJSON(filepath.Join(out.Directory, "selection.json"), out)
}

func pickAdvantageCurvePoint(points []AdvantageCurvePoint) int {
	best := 0
	for i := 1; i < len(points); i++ {
		if populationArenaMean(points[i].Selection) > populationArenaMean(points[best].Selection) {
			best = i
		}
	}
	return best
}

func confirmAdvantageCurveGain(ctx context.Context, out *AdvantageScaleReport, rules poker.Rules,
	b neural.Predictor, lineups []cfr.Lineup,
) error {
	p := out.Curve.Points[len(out.Curve.Points)/2]
	original := &wire.Model{Id: p.Trace.SHA256, Head: "advantage", Path: p.Trace.ModelPath}
	scores, err := evaluateFrozenPair(ctx, rules, out.Options, b, lineups, out.Arms[1].Advantage.GetModel(), original,
		advantageCurveWithinLargeDomain, out.Options.Blocks)
	if err != nil {
		return err
	}
	out.Curve.LargeGain = scores
	log.Printf("Advantage curve holdout selected large vs original large: %+.2f pp", populationArenaMean(scores))
	return nil
}

func evaluateFrozenPair(ctx context.Context, rules poker.Rules, o PolicyScaleOptions, b neural.Predictor, lineups []cfr.Lineup,
	challenger, original *wire.Model, domain uint64, blocks int,
) ([]cfr.Score, error) {
	var scores []cfr.Score
	for i, l := range lineups {
		s, err := cfr.Evaluate(ctx, rules, poker.Seed(o.Seed, domain, uint64(i)), blocks, o.Workers,
			&cfr.Counters{}, cfr.Network(b, challenger), cfr.Network(b, original), l)
		if err != nil {
			return nil, err
		}
		scores = append(scores, s)
	}
	return scores, nil
}
