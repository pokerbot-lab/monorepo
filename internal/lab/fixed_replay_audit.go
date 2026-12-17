package lab

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"math/bits"
	"os"

	"github.com/parquet-go/parquet-go"
	poker "github.com/pokerbot-lab/poker-core/game"
	wire "github.com/pokerbot-lab/poker-core/observation"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/cfr"
	"pokerlab/internal/ledger"
	"pokerlab/internal/objectstore"
)

const regretTolerance = 1e-7

type FixedReplayReport struct {
	Protocol        string                 `json:"protocol"`
	Run             string                 `json:"run"`
	Schema          string                 `json:"observation_schema"`
	FinalBlindLevel int                    `json:"final_blind_level"`
	Through         int                    `json:"through_iteration"`
	Tolerance       float64                `json:"zero_tolerance"`
	Points          []FixedReplayIteration `json:"iterations"`
}

type FixedReplayIteration struct {
	Iteration int               `json:"iteration"`
	Members   []FixedReplayLine `json:"members"`
}

type FixedReplayLine struct {
	Line              string               `json:"lineage"`
	Advantage         string               `json:"advantage_sha256"`
	Scanned           int64                `json:"full_replay_scan_rows"`
	Reservoir         int64                `json:"reservoir_rows"`
	HandStats         *RegretHandStats     `json:"fresh_regret_hand_bands,omitempty"`
	LateCoverage      *LateRegretStats     `json:"targeted_late_regret_coverage,omitempty"`
	FullRegret        *cfr.FullRegretStats `json:"full_tournament_regret,omitempty"`
	ChipRegret        *ChipRegretStats     `json:"hand_chip_regret,omitempty"`
	MatchedHand       *MatchedHandStats    `json:"matched_hand_regret,omitempty"`
	Retired           bool                 `json:"retired_by_replay_window,omitempty"`
	ObservationSample int                  `json:"ordered_observation_sample_rows,omitempty"`
	UniqueSample      int                  `json:"unique_observations_in_sample,omitempty"`
	Receipts          []RegretShardReceipt `json:"fresh_shards"`
	Total             RegretSignal         `json:"fresh_total"`
	ByHandBand        [3]RegretSignal      `json:"fresh_by_hand_band"`
	BySeatCount       [2]RegretSignal      `json:"fresh_by_mode_hu_3max"`
	LateBySeatCount   [2]RegretSignal      `json:"fresh_late_by_mode_hu_3max"`
	Arena             []cfr.Score          `json:"paired_policy_vs_own_iteration_1,omitempty"`
	maxHand           uint64
	additionalLeaves  uint64
	observationSample map[[32]byte]struct{}
}

type RegretShardReceipt struct {
	Reference string `json:"reference"`
	SHA256    string `json:"sha256"`
	Bytes     int64  `json:"bytes"`
}

type RegretSignal struct {
	Rows         uint64 `json:"rows"`
	Multi        uint64 `json:"multi_action_rows"`
	NearZero     uint64 `json:"multi_action_near_zero"`
	Spread       uint64 `json:"multi_action_has_target_spread"`
	UniqueBest   uint64 `json:"multi_action_has_unique_best_target"`
	Positive     uint64 `json:"multi_action_has_positive_target"`
	ExpiredClock uint64 `json:"rows_past_next_blind_deadline"`
}

// AuditFixedReplay inspects committed fresh rows only (not repeat replay) and
// holds one local verified shard at a time. It never starts a model worker.
func AuditFixedReplay(ctx context.Context, runID string, through int) (FixedReplayReport, error) {
	out := FixedReplayReport{Protocol: "fixed-cohort-fresh-regret-v1", Run: runID, Through: through, Tolerance: regretTolerance}
	setup, err := loadFixedPrefix(ctx, runID, through)
	if err != nil {
		return out, err
	}
	out.Schema = setup.rules.ObservationSchema()
	out.FinalBlindLevel = len(setup.rules.Levels) - 1
	tmp, err := os.CreateTemp("", "pokerlab-regret-audit-*.parquet")
	if err != nil {
		return out, err
	}
	defer os.Remove(tmp.Name())
	defer tmp.Close()
	for _, g := range setup.history {
		p := FixedReplayIteration{Iteration: g.Iteration}
		for _, c := range g.Population.Candidates {
			m := c.Member
			fresh := m.Replay[len(m.Replay)-1]
			line := FixedReplayLine{Line: m.Lineage, Advantage: m.Advantage.Model.Id,
				Scanned: m.Advantage.Seen, Reservoir: m.Advantage.Examples, HandStats: m.Stages[0].RegretHands,
				LateCoverage: m.Stages[0].LateCoverage, FullRegret: m.Stages[0].FullRegret,
				ChipRegret: m.Stages[0].ChipRegret, MatchedHand: m.Stages[0].MatchedHand, Arena: c.Results}
			if setup.options.ExpireRegretPayloads && g.Iteration <= setup.committed-terminalReplayWindow {
				line.Retired = true
				p.Members = append(p.Members, line)
				continue
			}
			for _, path := range fresh.Shards {
				a := setup.artifacts[setup.objects.Name(path)]
				if err := tmp.Truncate(0); err != nil {
					return out, err
				}
				if _, err := tmp.Seek(0, io.SeekStart); err != nil {
					return out, err
				}
				if err := setup.objects.StreamVerified(ctx, a, tmp); err != nil {
					return out, err
				}
				if err := line.scan(ctx, tmp, a.Bytes, g.Iteration, setup.rules); err != nil {
					return out, fmt.Errorf("%s: %w", a.Name, err)
				}
				line.Receipts = append(line.Receipts, RegretShardReceipt{path, a.Digest, a.Bytes})
			}
			want := [3]uint64{}
			if line.FullRegret != nil {
				want = line.FullRegret.ExamplesByHand
				if line.maxHand != line.FullRegret.MaxLabelHand {
					return out, fmt.Errorf("%s: fresh regret max hand does not match the full tournament receipt", m.ID)
				}
				completed := m.Stages[0].Roots - line.FullRegret.AbortedRoots
				if line.FullRegret.WinLeaves+line.FullRegret.LossLeaves != completed+line.additionalLeaves {
					return out, fmt.Errorf("%s: full-tree leaves do not match all legal branches in the replay", m.ID)
				}
			} else {
				want = line.HandStats.Examples
			}
			if line.ChipRegret != nil {
				r := line.HandStats.Reached
				if line.ChipRegret.Settled != r[0]+r[1]+r[2]+line.additionalLeaves {
					return out, fmt.Errorf("%s: hand settlements do not match all legal branches in replay", m.ID)
				}
			}
			if line.MatchedHand != nil {
				r := line.HandStats.Reached
				if line.MatchedHand.Settled != r[0]+r[1]+r[2]+line.additionalLeaves {
					return out, fmt.Errorf("%s: matched settlements do not match all legal branches in replay", m.ID)
				}
			}
			for i, band := range line.ByHandBand {
				if band.Rows != want[i] {
					return out, fmt.Errorf("%s: fresh regret band %d does not match the traversal receipt", m.ID, i)
				}
			}
			if l := line.LateCoverage; l != nil &&
				(l.Examples[0] > line.LateBySeatCount[1].Rows || l.Examples[1] > line.LateBySeatCount[0].Rows) {
				return out, fmt.Errorf("%s: targeted late rows exceed actual rows in a mode", m.ID)
			}
			line.UniqueSample = len(line.observationSample)
			line.observationSample = nil
			p.Members = append(p.Members, line)
		}
		out.Points = append(out.Points, p)
	}
	return out, nil
}

func loadFixedPrefix(ctx context.Context, runID string, through int) (runSetup, error) {
	var setup runSetup
	dsn := os.Getenv("POKERLAB_POSTGRES_DSN")
	if !supervisedRunID.MatchString(runID) || through < 1 || through > maxDirectChipGeneration || dsn == "" {
		return setup, fmt.Errorf("a valid run ID, committed iteration and PostgreSQL are required")
	}
	source, history, receipts, err := ledger.ReadCommittedPrefix(ctx, dsn, runID, through)
	if err != nil {
		return setup, err
	}
	if err := json.Unmarshal(source.Options, &setup.options); err != nil {
		return setup, err
	}
	if err := json.Unmarshal(source.Rules, &setup.rules); err != nil {
		return setup, err
	}
	o := setup.options
	if through > 64 && (!o.DirectAdvantage || o.MatchedHandLeaf != cfr.MatchedChip) {
		return setup, fmt.Errorf("only direct Advantage Chip EV supports loading beyond G64")
	}
	setup.archivedChip = o.MatchedHandLeaf == cfr.MatchedChip && source.Version == storedRecoveryVersion(o, true)
	if !o.PopulationFixedLines || o.ArtifactBucket == "" ||
		o.MatchedHandLeaf != "" && o.MatchedHandLeaf != cfr.MatchedChip ||
		source.Version != recoveryVersionFor(o) && !setup.archivedChip {
		return setup, fmt.Errorf("source is not a durable fixed cohort")
	}
	if o.MatchedHandLeaf == cfr.MatchedChip && !setup.archivedChip && o.Continuation != cfr.MatchedChip {
		return setup, fmt.Errorf("invalid Chip EV recipe")
	}
	if setup.rules.ExactBlindClock != setup.options.ExactBlindClock {
		return setup, fmt.Errorf("source clock schema does not match the run options")
	}
	if err := setup.rules.Validate(); err != nil {
		return setup, err
	}
	setup.objects, err = objectstore.Open(ctx, runID, setup.options.ArtifactBucket, false)
	if err != nil {
		return setup, err
	}
	setup.artifacts = make(map[string]ledger.Artifact, len(receipts))
	setup.committed, setup.state = source.Iteration, source.State
	for _, a := range receipts {
		setup.artifacts[a.Name] = a
	}
	if through <= o.baseGeneration() || len(history) != through-o.baseGeneration() || source.Iteration > o.Iterations {
		return setup, fmt.Errorf("generation %d is not part of a complete committed prefix of %s", through, runID)
	}
	if err := o.validatePinnedChipParent(runID, setup.artifacts); err != nil {
		return setup, err
	}
	if err := setup.loadHistory(history); err != nil {
		return setup, err
	}
	return setup, nil
}

func (l *FixedReplayLine) scan(ctx context.Context, f io.ReaderAt, size int64, iteration int, rules poker.Rules) error {
	file, err := parquet.OpenFile(f, size)
	if err != nil {
		return err
	}
	p := parquet.NewGenericReader[cfr.Example](file)
	defer p.Close()
	rows := make([]cfr.Example, 256)
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		n, err := p.Read(rows)
		for _, row := range rows[:n] {
			if e := l.observe(row, iteration, rules); e != nil {
				return e
			}
		}
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return err
		}
	}
}

func (l *FixedReplayLine) observe(row cfr.Example, iteration int, rules poker.Rules) error {
	var obs wire.Observation
	if err := proto.Unmarshal(row.Observation, &obs); err != nil {
		return err
	}
	if obs.ExactBlindClock != rules.ExactBlindClock {
		return fmt.Errorf("unexpected clock schema in regret example")
	}
	if row.Iteration != int32(iteration) || !validTargetWidth(len(row.Target)) || len(obs.Globals) < 6 ||
		obs.Legal == 0 || obs.Legal >= 1<<len(row.Target) || obs.Globals[1] < 2 || obs.Globals[1] > 3 || obs.Globals[2] < 1 {
		return fmt.Errorf("invalid fresh regret example")
	}
	if l.FullRegret != nil && l.ObservationSample < 20_000 {
		if l.observationSample == nil {
			l.observationSample = make(map[[32]byte]struct{})
		}
		l.observationSample[sha256.Sum256(row.Observation)] = struct{}{}
		l.ObservationSample++
	}
	level, left, elapsed := int(obs.Globals[3]), obs.Globals[4], obs.Globals[5]
	if level < 0 || level >= len(rules.Levels) || left < 0 || elapsed < 0 {
		return fmt.Errorf("invalid blind clock in regret example")
	}
	expired := rules.LevelHands == 0 && level+1 < len(rules.Levels) &&
		(left == 0 || rules.ExactBlindClock && left <= elapsed)
	low, high := math.Inf(1), math.Inf(-1)
	for i, v := range row.Target {
		x := float64(v)
		if math.IsNaN(x) || math.Abs(x) > 1+regretTolerance || obs.Legal&(1<<i) == 0 && x != 0 {
			return fmt.Errorf("nonfinite, out-of-range or illegal regret target")
		}
		if obs.Legal&(1<<i) != 0 {
			low, high = min(low, x), max(high, x)
		}
	}
	var target [poker.ActionCount]float32
	copy(target[:], row.Target)
	_, gap := probeBest(target, uint16(obs.Legal))
	band, mode := cfr.RegretHandBand(int(obs.Globals[2])), obs.Globals[1]-2
	l.maxHand = max(l.maxHand, uint64(obs.Globals[2]))
	if l.FullRegret != nil || l.ChipRegret != nil || l.MatchedHand != nil {
		// Opponents contribute exactly one edge. Every focal decision
		// contributes one additional leaf per legal action past the first.
		l.additionalLeaves += uint64(bits.OnesCount32(obs.Legal) - 1)
	}
	sinks := []*RegretSignal{&l.Total, &l.ByHandBand[band], &l.BySeatCount[mode]}
	if band == 2 {
		sinks = append(sinks, &l.LateBySeatCount[mode])
	}
	for _, s := range sinks {
		s.Rows++
		if expired {
			s.ExpiredClock++
		}
		if bits.OnesCount32(obs.Legal) >= 2 {
			s.Multi++
			if max(math.Abs(low), math.Abs(high)) <= regretTolerance {
				s.NearZero++
			}
			if high-low > regretTolerance {
				s.Spread++
			}
			if gap > regretTolerance {
				s.UniqueBest++
			}
			if high > regretTolerance {
				s.Positive++
			}
		}
	}
	return nil
}
