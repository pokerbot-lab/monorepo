package traverse

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/parquet-go/parquet-go"
	"pokerlab/internal/cfr"
)

// Full children can have millions of rows. Use compressed, private scratch
// instead of buffering them in RAM or publishing an unfinished root.
var terminalScratch = cfr.DatasetBudget{Limit: 512 << 20}

func terminalBranches(workers int) cfr.AtomicBranches {
	return func(ctx context.Context, n int, run cfr.Root, emit func(cfr.Example) error) error {
		dir, err := os.MkdirTemp("", "pokerlab-full-fork-")
		if err != nil {
			return err
		}
		sizes := make([]int64, n)
		path := func(i int) string { return filepath.Join(dir, fmt.Sprintf("%d.parquet", i)) }
		defer func() {
			for i, size := range sizes {
				if size != 0 && os.Remove(path(i)) == nil {
					terminalScratch.ReleaseScratch(size)
				}
			}
			_ = os.Remove(dir)
		}()
		if err := cfr.Parallel(ctx, n, workers, func(ctx context.Context, i int) error {
			if err := cfr.WriteShard(ctx, path(i), &terminalScratch, func(emit func(cfr.Example) error) error {
				return run(ctx, i, emit)
			}); err != nil {
				return err
			}
			info, err := os.Stat(path(i))
			if err == nil {
				sizes[i] = info.Size()
			}
			return err
		}); err != nil {
			return err
		}
		for i, size := range sizes {
			if err := emitTerminalBranch(ctx, path(i), size, emit); err != nil {
				return err
			}
		}
		return nil
	}
}

// Small hand trees normally fit in the shared memory budget. Spill and
// merge in action order only after all children finish.
func handBranches(workers int) cfr.AtomicBranches {
	return func(ctx context.Context, n int, run cfr.Root, emit func(cfr.Example) error) error {
		spool := newRootSpool()
		defer spool.close()
		frames := make([][]rootFrame, n)
		err := cfr.Parallel(ctx, n, workers, func(ctx context.Context, i int) error {
			var err error
			frames[i], err = spool.collect(ctx, i, run)
			return err
		})
		if err != nil {
			return err
		}
		for _, branch := range frames {
			for _, frame := range branch {
				if err := spool.emit(frame, emit); err != nil {
					return err
				}
			}
		}
		return nil
	}
}

func emitTerminalBranch(ctx context.Context, path string, size int64, emit func(cfr.Example) error) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	parquetFile, err := parquet.OpenFile(f, size)
	if err != nil {
		return err
	}
	r := parquet.NewGenericReader[cfr.Example](parquetFile)
	defer r.Close()
	batch := make([]cfr.Example, 128)
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		n, err := r.Read(batch)
		for _, row := range batch[:n] {
			if err := emit(row); err != nil {
				return err
			}
		}
		clear(batch[:n])
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return err
		}
	}
}
