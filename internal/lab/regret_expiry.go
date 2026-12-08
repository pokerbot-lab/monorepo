package lab

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"pokerlab/internal/ledger"
	"pokerlab/internal/objectstore"
)

// Keep the ledger's digest and original path, not the data once it leaves
// the replay window of a newer atomic commit.
func retiredRegretArtifacts(o Options, history []Generation, dir string, objects *objectstore.Store) (map[string]bool, error) {
	retired := make(map[string]bool)
	if !o.ExpireRegretPayloads || len(history) <= terminalReplayWindow {
		return retired, nil
	}
	nameOf := func(ref string) string {
		if objects != nil {
			return objects.Name(ref)
		}
		if filepath.Dir(ref) == dir {
			return filepath.Base(ref)
		}
		return ""
	}
	live := make(map[string]bool)
	for _, c := range history[len(history)-1].Population.Candidates {
		for _, span := range c.Member.Replay {
			for _, p := range span.Shards {
				live[nameOf(p)] = true
			}
		}
	}
	for _, g := range history[:len(history)-terminalReplayWindow] {
		for _, c := range g.Population.Candidates {
			m := c.Member
			current := m.Replay[len(m.Replay)-1]
			for i, p := range current.Shards {
				name := nameOf(p)
				key := fmt.Sprintf("%s-regret-%04d-%05d", m.ID, g.Iteration, i)
				if live[name] || !fixedTaskArtifact(name, key, ".parquet") {
					return nil, fmt.Errorf("refusing to retire unexpected or live regret path %q", p)
				}
				retired[name] = true
			}
		}
	}
	return retired, nil
}

func removeLocalRetired(dir, name string) (int64, error) {
	if filepath.Base(name) != name || (!strings.HasSuffix(name, ".parquet") && !strings.HasSuffix(name, ".pt")) {
		return 0, fmt.Errorf("unsafe local retirement path %q", name)
	}
	path := filepath.Join(dir, name)
	info, err := os.Lstat(path)
	if errors.Is(err, os.ErrNotExist) {
		return 0, nil
	}
	if err != nil {
		return 0, err
	}
	if !info.Mode().IsRegular() {
		return 0, fmt.Errorf("retired regret artifact is not a regular file: %s", path)
	}
	if err := os.Remove(path); err != nil {
		return 0, err
	}
	return info.Size(), nil
}

func (r *run) expireCommittedRegrets(ctx context.Context, receipts map[string]ledger.Artifact) error {
	if !r.options.ExpireRegretPayloads {
		return nil
	}
	history := r.options.chipRetentionHistory(r.history, r.objects)
	if len(history) <= terminalReplayWindow {
		return nil
	}
	// Previous retirements are handled at their commit or during recovery.
	window := history[len(history)-terminalReplayWindow-1:]
	retired, err := retiredRegretArtifacts(r.options, window, r.dir, r.objects)
	if err != nil {
		return err
	}
	for name := range retired {
		a := receipts[name]
		if a.Name != name || a.Bytes <= 0 || a.Digest == "" {
			return fmt.Errorf("retired regret artifact lacks a committed receipt: %s", name)
		}
		if _, err := removeLocalRetired(r.dir, name); err != nil {
			return err
		}
		if r.objects != nil {
			if err := r.objects.RemoveArtifact(ctx, name); err != nil {
				return err
			}
		}
		r.budget.ReleaseScratch(a.Bytes)
	}
	return nil
}
