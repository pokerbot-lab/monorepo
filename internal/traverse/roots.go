package traverse

import (
	"context"
	"errors"
	"sync"

	"pokerlab/internal/cfr"
)

// orderedRoots allows several roots to wait for inference at once while
// emitting the same root-major Parquet order as the serial traversal.
func orderedRoots(ctx context.Context, n, workers int, run cfr.Root, emit func(cfr.Example) error) error {
	if workers == 1 || n == 1 {
		for i := range n {
			if err := run(ctx, i, emit); err != nil {
				return err
			}
		}
		return nil
	}
	return spoolRoots(ctx, n, workers, newRootSpool(), run, emit)
}

// spoolRoots releases a compute slot when its root finishes, not when that
// root's turn to publish arrives. The merger alone waits for root order.
func spoolRoots(ctx context.Context, n, workers int, spool *rootSpool, run cfr.Root, emit func(cfr.Example) error) error {
	return mergeRootWork(ctx, n, workers, spool, run, emit, false)
}

// Banked trees always stage the whole root, even on a one-slot lease. Serial
// branches may have emitted rows before a sibling hits the depth guard.
func orderedBankedTrees(ctx context.Context, n, workers int, run cfr.Root, emit func(cfr.Example) error) error {
	return mergeRootWork(ctx, n, workers, newRootSpool(), run, emit, true)
}

func mergeRootWork(ctx context.Context, n, workers int, spool *rootSpool, run cfr.Root, emit func(cfr.Example) error, discardDepth bool) error {
	ctx, cancel := context.WithCancelCause(ctx)
	var mu sync.Mutex
	finished := make(map[int][]rootFrame)
	wake := make(chan struct{}, 1)
	done := make(chan struct{})
	go func() {
		defer close(done)
		err := cfr.Parallel(ctx, n, workers, func(ctx context.Context, i int) error {
			frames, err := spool.collect(ctx, i, run)
			if discardDepth && errors.Is(err, cfr.ErrFullRegretDepth) {
				spool.discard(frames)
				frames, err = nil, nil
			}
			if err != nil {
				cancel(err)
				return err
			}
			mu.Lock()
			finished[i] = frames
			mu.Unlock()
			select {
			case wake <- struct{}{}:
			default:
			}
			return nil
		})
		if err != nil {
			cancel(err)
		}
	}()
	defer func() {
		cancel(nil)
		<-done
		spool.close()
	}()
	checkedEmit := func(e cfr.Example) error {
		if err := context.Cause(ctx); err != nil {
			return err
		}
		return emit(e)
	}
	for i := range n {
		for {
			mu.Lock()
			frames, ready := finished[i]
			delete(finished, i)
			mu.Unlock()
			if ready {
				for _, frame := range frames {
					if err := spool.emit(frame, checkedEmit); err != nil {
						cancel(err)
						return err
					}
				}
				break
			}
			select {
			case <-ctx.Done():
				return context.Cause(ctx)
			case <-wake:
			}
		}
	}
	<-done
	return context.Cause(ctx)
}
