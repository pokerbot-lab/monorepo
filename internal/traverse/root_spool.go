package traverse

import (
	"context"
	"fmt"
	"io"
	"os"
	"sync"
	"sync/atomic"

	"pokerlab/internal/cfr"
	"pokerlab/internal/wire"

	"google.golang.org/protobuf/proto"
)

const rootFrameRows = 32
const rootMemoryLimit = 32 << 20
const rootScratchLimit = 512 << 20

// The budgets are per process, shared across leases (or inline shards).
var (
	rootMemory  = spoolBudget{limit: rootMemoryLimit}
	rootScratch = spoolBudget{limit: rootScratchLimit}
)

type spoolBudget struct {
	limit int64
	used  atomic.Int64
}

func (b *spoolBudget) reserve(bytes int64) bool {
	for held := b.used.Load(); bytes <= b.limit-held; held = b.used.Load() {
		if b.used.CompareAndSwap(held, held+bytes) {
			return true
		}
	}
	return false
}

type rootFrame struct {
	rows   []cfr.Example
	memory int64
	offset int64
	size   int
}

type rootSpool struct {
	mem, disk *spoolBudget
	dir       string
	memHeld   atomic.Int64
	mu        sync.Mutex
	file      *os.File
	remove    string
	diskHeld  int64
}

func newRootSpool() *rootSpool { return &rootSpool{mem: &rootMemory, disk: &rootScratch} }

func (s *rootSpool) collect(ctx context.Context, index int, run cfr.Root) ([]rootFrame, error) {
	var frames []rootFrame
	var rows []cfr.Example
	flush := func() error {
		if len(rows) == 0 {
			return nil
		}
		frame, err := s.store(rows)
		if err != nil {
			return err
		}
		frames = append(frames, frame)
		rows = nil // The in-memory frame may still own the old backing array.
		return nil
	}
	err := run(ctx, index, func(e cfr.Example) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		if rows == nil {
			rows = make([]cfr.Example, 0, rootFrameRows)
		}
		rows = append(rows, e)
		if len(rows) == rootFrameRows {
			return flush()
		}
		return nil
	})
	if err == nil {
		err = flush()
	}
	return frames, err
}

func (s *rootSpool) store(rows []cfr.Example) (rootFrame, error) {
	// Account conservatively for the row headers and their backing arrays.
	memory := int64(64*cap(rows) + 128)
	for _, row := range rows {
		memory += int64(cap(row.Observation) + 4*cap(row.Target))
	}
	if s.mem.reserve(memory) {
		s.memHeld.Add(memory)
		return rootFrame{rows: rows, memory: memory}, nil
	}

	batch := &wire.TraverseExamples{Rows: make([]*wire.TraverseExample, len(rows))}
	for i, r := range rows {
		batch.Rows[i] = &wire.TraverseExample{Observation: r.Observation, Target: r.Target, Iteration: r.Iteration}
	}
	bytes, err := proto.Marshal(batch)
	if err != nil {
		return rootFrame{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.disk.reserve(int64(len(bytes))) {
		return rootFrame{}, fmt.Errorf("traversal scratch quota exceeded (%d bytes per process)", s.disk.limit)
	}
	offset := s.diskHeld
	s.diskHeld += int64(len(bytes))
	if s.file == nil {
		f, err := os.CreateTemp(s.dir, ".pokerlab-roots-*.spool")
		if err != nil {
			return rootFrame{}, fmt.Errorf("create traversal scratch: %w", err)
		}
		s.file = f
		if err := os.Remove(f.Name()); err != nil {
			// POSIX unlinks an open file, so SIGKILL leaves no file behind.
			s.remove = f.Name()
		}
	}
	if n, err := s.file.WriteAt(bytes, offset); err != nil || n != len(bytes) {
		if err == nil {
			err = io.ErrShortWrite
		}
		return rootFrame{}, fmt.Errorf("write traversal scratch: %w", err)
	}
	return rootFrame{offset: offset, size: len(bytes)}, nil
}

func (s *rootSpool) emit(frame rootFrame, emit func(cfr.Example) error) error {
	if frame.rows != nil {
		defer s.releaseMemory(frame.memory)
		for _, row := range frame.rows {
			if err := emit(row); err != nil {
				return err
			}
		}
		return nil
	}
	s.mu.Lock()
	f := s.file
	s.mu.Unlock()
	data := make([]byte, frame.size)
	if _, err := f.ReadAt(data, frame.offset); err != nil {
		return fmt.Errorf("read traversal scratch: %w", err)
	}
	var batch wire.TraverseExamples
	if err := proto.Unmarshal(data, &batch); err != nil {
		return err
	}
	for _, row := range batch.Rows {
		if err := emit(cfr.Example{Observation: row.Observation, Target: row.Target, Iteration: row.Iteration}); err != nil {
			return err
		}
	}
	return nil
}

func (s *rootSpool) releaseMemory(bytes int64) {
	if bytes != 0 {
		s.memHeld.Add(-bytes)
		s.mem.used.Add(-bytes)
	}
}

func (s *rootSpool) discard(frames []rootFrame) {
	for _, f := range frames {
		s.releaseMemory(f.memory)
	}
	// Disk frames are never replayed. Their append-only space is released
	// with the shard spool, so a sibling's offsets cannot change.
}

// close must run after collectors and the merger have stopped.
func (s *rootSpool) close() {
	if s.file != nil {
		_ = s.file.Close()
	}
	if s.remove != "" {
		_ = os.Remove(s.remove)
	}
	s.mem.used.Add(-s.memHeld.Load())
	s.disk.used.Add(-s.diskHeld)
}
