package cfr

import (
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"

	"github.com/parquet-go/parquet-go"
	"github.com/parquet-go/parquet-go/compress/zstd"
)

type Root func(context.Context, int, func(Example) error) error

type DatasetBudget struct {
	Limit int64
	used  atomic.Int64
}

func (q *DatasetBudget) Used() int64 { return q.used.Load() }

// ReleaseScratch releases a staged file's bytes after its owner deletes it.
func (q *DatasetBudget) ReleaseScratch(n int64) { q.used.Add(-n) }

// AccountExisting is called before any writers start on resume. Uncommitted
// files consume disk too, even though they never enter the replay dataset.
func (q *DatasetBudget) AccountExisting(n int64) error {
	if n < 0 || q.Limit > 0 && n > q.Limit {
		return fmt.Errorf("existing Parquet or staging data exceeds the run budget")
	}
	q.used.Store(n)
	return nil
}

type budgetWriter struct {
	dst     io.Writer
	budget  *DatasetBudget
	written int64
}

func (w *budgetWriter) Write(p []byte) (int, error) {
	size := int64(len(p))
	if used := w.budget.used.Add(size); w.budget.Limit > 0 && used > w.budget.Limit {
		w.budget.used.Add(-size)
		return 0, fmt.Errorf("Parquet budget exceeded (%d bytes)", w.budget.Limit)
	}
	n, err := w.dst.Write(p)
	w.budget.used.Add(int64(n) - size)
	w.written += int64(n)
	return n, err
}

// Shards bounds concurrency independently of the total number of roots.
// Each finished file is immutable and published by atomic rename.
func Shards(ctx context.Context, dir, prefix string, roots, shardSize, workers int, counts *Counters, budget *DatasetBudget, root Root) ([]string, error) {
	n := (roots + shardSize - 1) / shardSize
	paths := make([]string, n)
	err := Parallel(ctx, n, workers, func(ctx context.Context, i int) error {
		path := filepath.Join(dir, fmt.Sprintf("%s-%05d.parquet", prefix, i))
		err := WriteShard(ctx, path, budget, func(emit func(Example) error) error {
			for j := i * shardSize; j < min(roots, (i+1)*shardSize); j++ {
				if err := root(ctx, j, emit); err != nil {
					return fmt.Errorf("root %d: %w", j, err)
				}
				counts.Roots.Add(1)
			}
			return nil
		})
		if err != nil {
			return err
		}
		paths[i] = path
		counts.Shards.Add(1)
		return nil
	})
	return paths, err
}

// WriteShard stages an entire attempt. If emit fails or the producer
// disconnects, neither a Parquet file nor its disk allocation is published.
func WriteShard(ctx context.Context, path string, budget *DatasetBudget, produce func(func(Example) error) error) error {
	f, err := os.CreateTemp(filepath.Dir(path), ".shard-*.tmp")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	defer f.Close()
	dst := &budgetWriter{dst: f, budget: budget}
	var published bool
	defer func() {
		if !published {
			budget.used.Add(-dst.written)
		}
	}()
	w := parquet.NewGenericWriter[Example](dst, parquet.Compression(&zstd.Codec{}),
		parquet.PageBufferSize(16<<10), parquet.MaxRowsPerRowGroup(4096))
	buffer := make([]Example, 0, 64)
	flush := func() error {
		if len(buffer) == 0 {
			return nil
		}
		_, err := w.Write(buffer)
		clear(buffer)
		buffer = buffer[:0]
		return err
	}
	if err := produce(func(e Example) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		buffer = append(buffer, e)
		if len(buffer) == cap(buffer) {
			return flush()
		}
		return nil
	}); err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := flush(); err != nil {
		return err
	}
	if err := w.Close(); err != nil {
		return err
	}
	if err := f.Sync(); err != nil {
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	// Do not silently replace an already committed shard.
	if err := os.Link(f.Name(), path); err != nil {
		return err
	}
	published = true
	return nil
}

func Parallel(ctx context.Context, n, workers int, run func(context.Context, int) error) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	jobs := make(chan int)
	var wg sync.WaitGroup
	var first error
	var once sync.Once
	for range min(n, workers) {
		wg.Go(func() {
			for j := range jobs {
				if err := run(ctx, j); err != nil {
					once.Do(func() { first = err; cancel() })
					return
				}
			}
		})
	}
produce:
	for j := range n {
		select {
		case jobs <- j:
		case <-ctx.Done():
			break produce
		}
	}
	close(jobs)
	wg.Wait()
	if first != nil {
		return first
	}
	return ctx.Err()
}
