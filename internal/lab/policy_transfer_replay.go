package lab

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"path/filepath"
	"slices"

	poker "github.com/pokerbot-lab/poker-core/game"
	coreobs "github.com/pokerbot-lab/poker-core/observation"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/wire"
)

type PolicyTransferTargets struct {
	Rows      int64   `json:"rows"`
	Changed   int64   `json:"rows_changed_vs_mixture"`
	Variation float64 `json:"mean_total_variation_vs_mixture"`
}

type transferBatcher func(context.Context, *wire.Model, [][]byte) ([]neural.Vector, error)

func validTargetWidth(n int) bool { return n == 6 || n == poker.ActionCount }

// Use the same regret matching as ordinary inference, not softmax of
// Advantage values. Only the label changes; the behavior trajectories
// and their order are fixed by the input shards.
func transferTarget(mask uint16, x cfr.Example, v neural.Vector) (cfr.Targets, float64, error) {
	var target cfr.Targets
	if mask == 0 || !validTargetWidth(len(x.Target)) || mask >= 1<<len(x.Target) || x.Iteration != 1 {
		return target, 0, fmt.Errorf("invalid source Strategy label")
	}
	for _, x := range v {
		if n := float64(x); math.IsInf(n, 0) || math.IsNaN(n) {
			return target, 0, fmt.Errorf("nonfinite Advantage output")
		}
	}
	var sum, tv float64
	p := cfr.FromNetwork(v, mask, false)
	for j, y := range x.Target {
		f := float64(y)
		if !(f >= 0 && f <= 1) || mask&(1<<j) == 0 && f != 0 {
			return target, 0, fmt.Errorf("invalid source Strategy probability")
		}
		sum += f
		target[j] = float32(p[j])
		tv += math.Abs(float64(target[j]) - f)
	}
	if math.Abs(sum-1) > 2e-6 {
		return target, 0, fmt.Errorf("unnormalized source Strategy probability")
	}
	return target, tv / 2, nil
}

func relabelTransferReplay(ctx context.Context, dir string, paths []string, teacher *wire.Model, infer transferBatcher,
) ([]string, []ScaleShard, PolicyTransferTargets, error) {
	var stats PolicyTransferTargets
	var relabeled []string
	var receipts []ScaleShard
	budget := &cfr.DatasetBudget{Limit: 512 << 20}
	const batch = 1024
	var variation float64
	for i, path := range paths {
		dst := filepath.Join(dir, fmt.Sprintf("strategy-%05d.parquet", i))
		err := cfr.WriteShard(ctx, dst, budget, func(emit func(cfr.Example) error) error {
			rows := make([]cfr.Example, 0, batch)
			obs := make([][]byte, 0, batch)
			masks := make([]uint16, 0, batch)
			flush := func() error {
				if len(rows) == 0 {
					return nil
				}
				values, err := infer(ctx, teacher, obs)
				if err != nil {
					return err
				}
				if len(values) != len(rows) {
					return fmt.Errorf("Advantage replay relabel count mismatch")
				}
				for j, v := range values {
					x := rows[j]
					t, tv, err := transferTarget(masks[j], x, v)
					if err != nil {
						return err
					}
					x.Target = t[:len(x.Target)]
					if err := emit(x); err != nil {
						return err
					}
					stats.Rows++
					if tv > 1e-6 {
						stats.Changed++
					}
					variation += tv
				}
				clear(rows)
				clear(obs)
				rows, obs, masks = rows[:0], obs[:0], masks[:0]
				return nil
			}
			if err := scanPolicyShard(ctx, path, func(x cfr.Example, _ int) error {
				var o coreobs.Observation
				if err := proto.Unmarshal(x.Observation, &o); err != nil {
					return err
				}
				if o.Legal == 0 || o.Legal >= 1<<poker.ActionCount {
					return fmt.Errorf("invalid Strategy legal mask")
				}
				x.Observation, x.Target = slices.Clone(x.Observation), slices.Clone(x.Target)
				rows, obs, masks = append(rows, x), append(obs, x.Observation), append(masks, uint16(o.Legal))
				if len(rows) == batch {
					return flush()
				}
				return nil
			}); err != nil {
				return err
			}
			return flush()
		})
		if err != nil {
			return nil, nil, stats, err
		}
		a, err := inspectArtifact(ctx, dst)
		if err != nil {
			return nil, nil, stats, err
		}
		relabeled = append(relabeled, dst)
		receipts = append(receipts, ScaleShard{Reference: path, LocalPath: dst, SHA256: a.Digest, Bytes: a.Bytes})
	}
	if stats.Rows > 0 {
		stats.Variation = variation / float64(stats.Rows)
	}
	return relabeled, receipts, stats, nil
}

func transferObservationDigest(ctx context.Context, paths []string) (string, int64, error) {
	h := sha256.New()
	var n int64
	var length [4]byte
	for _, path := range paths {
		if err := scanPolicyShard(ctx, path, func(x cfr.Example, _ int) error {
			binary.LittleEndian.PutUint32(length[:], uint32(len(x.Observation)))
			_, _ = h.Write(length[:])
			_, _ = h.Write(x.Observation)
			n++
			return nil
		}); err != nil {
			return "", 0, err
		}
	}
	return hex.EncodeToString(h.Sum(nil)), n, nil
}
