package vrrun

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"log"
	"os"
	"path/filepath"

	"pokerlab/internal/ledger"
	"pokerlab/internal/vr"
)

// WatchAudits consumes only immutable policy archives and writes reports to
// a separate directory. Nothing from this path is consulted by training.
func WatchAudits(ctx context.Context, b *Broker, dsn, bucket, id, directory string, seed uint64, blocks, workers int) error {
	if !runIDPattern.MatchString(id) || directory == "" || dsn == "" || blocks < 2 || blocks > 100000 ||
		workers < 1 || workers > 1024 {
		return fmt.Errorf("invalid VR audit service configuration")
	}
	if err := os.MkdirAll(directory, 0700); err != nil {
		return err
	}
	return ledger.WithVRArchiveNotifications(ctx, dsn, func(next func(context.Context) (string, error)) error {
		for {
			archives, err := ledger.ReadVRArchives(ctx, dsn, id, vr.Protocol)
			if err != nil {
				return err
			}
			for _, a := range archives {
				if !shaRE.MatchString(a.SHA256) {
					return fmt.Errorf("invalid SHA in VR archive index")
				}
				name := fmt.Sprintf("%s-i%05d-%s-s%d-b%d.json", id, a.Iteration, a.SHA256, seed, blocks)
				path := filepath.Join(directory, name)
				if _, err := os.Stat(path); err == nil {
					continue
				} else if !errors.Is(err, fs.ErrNotExist) {
					return err
				}
				log.Printf("vr audit %s iteration=%d blocks=%d", id, a.Iteration, blocks)
				report, err := Audit(ctx, b, dsn, bucket, SnapshotID{id, a.Iteration, a.SHA256}, SnapshotID{}, seed, blocks, workers)
				if err != nil {
					return err
				}
				if err := saveAudit(path, report); err != nil {
					return err
				}
				log.Printf("vr audit %s iteration=%d report=%s", id, a.Iteration, path)
			}
			for {
				got, err := next(ctx)
				if err != nil {
					return err
				}
				if got == id {
					break
				}
			}
		}
	})
}

func saveAudit(path string, r any) error {
	f, err := os.CreateTemp(filepath.Dir(path), ".audit-")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	enc := json.NewEncoder(f)
	enc.SetIndent("", "  ")
	err = enc.Encode(r)
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return err
	}
	return os.Link(f.Name(), path) // atomic and never overwrites an earlier report
}
