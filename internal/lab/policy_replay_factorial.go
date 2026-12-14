package lab

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"

	"github.com/parquet-go/parquet-go"
	poker "github.com/pokerbot-lab/poker-core/game"
	wire "github.com/pokerbot-lab/poker-core/observation"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/cfr"
)

const policyStrataCount = 8 // 2 and 3 active seats, each at four streets

type PolicyReplayStratum struct {
	Active int    `json:"active"`
	Street int    `json:"street"`
	Rows   uint64 `json:"rows"`
	Weight int32  `json:"integer_loss_weight"`
}

type PolicyStratumQuality struct {
	Active  int           `json:"active"`
	Street  int           `json:"street"`
	Quality PolicyQuality `json:"quality"`
}

type PolicyFactorialResult struct {
	Arm     string      `json:"arm"`
	Results []cfr.Score `json:"vs_unweighted_short"`
}

func policyStratum(active, street int) (int, error) {
	if active < 2 || active > poker.Seats || street < 0 || street > 3 {
		return 0, fmt.Errorf("invalid Strategy geometry %d/%d", active, street)
	}
	return (active-2)*4 + street, nil
}

func scanPolicyShard(ctx context.Context, path string, visit func(cfr.Example, int) error) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return err
	}
	p, err := parquet.OpenFile(f, st.Size())
	if err != nil {
		return err
	}
	reader := parquet.NewGenericReader[cfr.Example](p)
	defer reader.Close()
	rows := make([]cfr.Example, 256)
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		n, err := reader.Read(rows)
		for _, x := range rows[:n] {
			var o wire.Observation
			if err := proto.Unmarshal(x.Observation, &o); err != nil {
				return err
			}
			if x.Iteration != 1 || len(o.Globals) != 32 {
				return fmt.Errorf("expected uniformly weighted Strategy rows with 32 globals")
			}
			i, err := policyStratum(int(o.Globals[1]), int(o.Globals[0]))
			if err != nil {
				return err
			}
			if err := visit(x, i); err != nil {
				return err
			}
		}
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return err
		}
		if n == 0 {
			return io.ErrNoProgress
		}
	}
}

// Only the numeric loss weight (carried in the existing Iteration column)
// changes. Keep the same observations, targets, shard order and minibatch RNG.
// This transformation is audit-only and does not edit a committed corpus.
func stageWeightedPolicyReplay(ctx context.Context, dir string, paths []string) ([]string, []ScaleShard, []PolicyReplayStratum, error) {
	var counts [policyStrataCount]uint64
	for _, p := range paths {
		if err := scanPolicyShard(ctx, p, func(_ cfr.Example, i int) error { counts[i]++; return nil }); err != nil {
			return nil, nil, nil, err
		}
	}
	var largest uint64
	for _, n := range counts {
		largest = max(largest, n)
	}
	if largest == 0 {
		return nil, nil, nil, fmt.Errorf("empty Strategy replay")
	}
	var weights [policyStrataCount]int32
	var strata []PolicyReplayStratum
	for i, n := range counts {
		if n == 0 {
			continue
		}
		weights[i] = int32(min(64, math.Round(16*math.Sqrt(float64(largest)/float64(n)))))
		strata = append(strata, PolicyReplayStratum{2 + i/4, i % 4, n, weights[i]})
	}
	var weighted []string
	var staged []ScaleShard
	budget := &cfr.DatasetBudget{Limit: 512 << 20}
	for i, p := range paths {
		dst := filepath.Join(dir, fmt.Sprintf("weighted-strategy-%05d.parquet", i))
		if err := cfr.WriteShard(ctx, dst, budget, func(emit func(cfr.Example) error) error {
			return scanPolicyShard(ctx, p, func(x cfr.Example, class int) error {
				x.Iteration = weights[class]
				return emit(x)
			})
		}); err != nil {
			return nil, nil, nil, err
		}
		a, err := inspectArtifact(ctx, dst)
		if err != nil {
			return nil, nil, nil, err
		}
		weighted = append(weighted, dst)
		staged = append(staged, ScaleShard{Reference: p, LocalPath: dst, SHA256: a.Digest, Bytes: a.Bytes})
	}
	return weighted, staged, strata, nil
}
