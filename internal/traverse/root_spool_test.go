package traverse

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strings"
	"testing"
	"time"

	"pokerlab/internal/cfr"
)

func TestSlowFirstRootDoesNotBlockOtherComputeSlots(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 4*time.Second)
	defer cancel()
	const roots, rowsPerRoot = 6, rootFrameRows + 3
	s := &rootSpool{mem: &spoolBudget{}, disk: &spoolBudget{limit: 1 << 20}, dir: t.TempDir()}
	unblock := make(chan struct{})
	run := func(ctx context.Context, i int, emit func(cfr.Example) error) error {
		if i == 0 {
			select {
			case <-unblock:
			case <-ctx.Done():
				return ctx.Err()
			}
		}
		if i == roots-1 {
			close(unblock)
		}
		for j := range rowsPerRoot {
			if err := emit(cfr.Example{Observation: []byte{byte(i), byte(j)}, Target: []float32{float32(j) / 17},
				Iteration: 1}); err != nil {
				return err
			}
		}
		return nil
	}
	n := 0
	err := spoolRoots(ctx, roots, 2, s, run, func(e cfr.Example) error {
		i, j := n/rowsPerRoot, n%rowsPerRoot
		n++
		if len(e.Observation) != 2 || e.Observation[0] != byte(i) || e.Observation[1] != byte(j) ||
			len(e.Target) != 1 || e.Target[0] != float32(j)/17 || e.Iteration != 1 {
			return fmt.Errorf("incorrect row %d: %+v", n-1, e)
		}
		return nil
	})
	if n != roots*rowsPerRoot || err != nil {
		t.Fatalf("got %d rows, want %d: %v", n, roots*rowsPerRoot, err)
	}
	if files, err := os.ReadDir(s.dir); err != nil || len(files) > 0 || s.file == nil || s.disk.used.Load() != 0 {
		t.Fatalf("scratch not used or not cleaned up: %v, %v", files, err)
	}
}

func TestSpoolReleasesBudgetsOnFailure(t *testing.T) {
	errWriter := errors.New("Parquet write failed")
	run := func(ctx context.Context, i int, emit func(cfr.Example) error) error {
		for range 80 {
			if err := emit(cfr.Example{Observation: []byte{1, 2}, Target: []float32{1}, Iteration: 1}); err != nil {
				return err
			}
		}
		return nil
	}
	for _, disk := range []int64{0, 1 << 20} {
		s := &rootSpool{mem: &spoolBudget{limit: 3000}, disk: &spoolBudget{limit: disk}, dir: t.TempDir()}
		err := spoolRoots(t.Context(), 4, 2, s, run, func(e cfr.Example) error { return errWriter })
		if disk > 0 && !errors.Is(err, errWriter) || disk == 0 && (err == nil || !strings.Contains(err.Error(), "scratch quota")) {
			t.Fatalf("incorrect failure (%d bytes): %v", disk, err)
		}
		if s.mem.used.Load() != 0 || s.disk.used.Load() != 0 {
			t.Fatalf("leaked spool budget: memory %d, scratch %d", s.mem.used.Load(), s.disk.used.Load())
		}
	}
}

func TestBankedSpoolDiscardsAllRowsFromDepthAbortedRoot(t *testing.T) {
	for _, limit := range []int64{0, 1 << 20} {
		for _, workers := range []int{1, 4} {
			s := &rootSpool{mem: &spoolBudget{limit: limit}, disk: &spoolBudget{limit: 1 << 20}, dir: t.TempDir()}
			const roots, rowsPerTree = 7, rootFrameRows*2 + 11
			run := func(ctx context.Context, i int, emit func(cfr.Example) error) error {
				for j := range rowsPerTree {
					if err := emit(cfr.Example{Observation: []byte{byte(i), byte(j)}, Iteration: 1}); err != nil {
						return err
					}
				}
				if i == 2 {
					return fmt.Errorf("late sibling: %w", cfr.ErrFullRegretDepth)
				}
				return nil
			}
			n := 0
			err := mergeRootWork(t.Context(), roots, workers, s, run, func(e cfr.Example) error {
				i, j := n/rowsPerTree, n%rowsPerTree
				if i >= 2 {
					i++
				}
				n++
				if e.Observation[0] != byte(i) || e.Observation[1] != byte(j) {
					return fmt.Errorf("partial or reordered root: %v at row %d", e.Observation, n)
				}
				return nil
			}, true)
			if err != nil || n != (roots-1)*rowsPerTree || s.mem.used.Load() != 0 || s.disk.used.Load() != 0 {
				t.Fatalf("atomic depth discard failed (memory=%d, workers=%d): %d rows, %v", limit, workers, n, err)
			}
		}
	}
}
