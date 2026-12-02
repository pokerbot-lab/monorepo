package vrrun

import (
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"pokerlab/internal/ledger"
	"pokerlab/internal/vr"
)

type HeadWatch struct {
	Run, Directory                    string
	From, Workers, Quick, Deep, Every int
	Seed                              uint64
	Reference                         SnapshotID
}

// WatchHeads is intentionally independent of training services and locks.
// Recover the live backlog on restart without asking the trainer to retain
// weights longer or to wait for an audit.
func WatchHeads(ctx context.Context, b *Broker, dsn, bucket string, w HeadWatch) error {
	if !runIDPattern.MatchString(w.Run) || dsn == "" || w.Directory == "" || w.From < 1 ||
		w.Workers < 1 || w.Workers > 1024 || w.Quick < 2 || w.Quick > 100000 ||
		w.Deep < 2 || w.Deep > 100000 || w.Every < 1 ||
		(w.Reference.Run != "") != (w.Reference.Iteration > 0) {
		return fmt.Errorf("invalid head watch configuration")
	}
	if err := os.MkdirAll(w.Directory, 0700); err != nil {
		return err
	}
	log.Printf("vr head arena %s watching committed iterations from %d", w.Run, w.From)
	ticker := time.NewTicker(10 * time.Second)
	defer ticker.Stop()
	cursor := w.From
	for {
		latest, _, err := ledger.ReadGeneration(ctx, dsn, w.Run, vr.Protocol, 0)
		if err != nil {
			if ctx.Err() == nil {
				log.Printf("vr head arena has no readable commit: %v", err)
			}
		} else {
			if cursor < latest.Iteration-2 {
				log.Printf("vr head arena skipping expired iterations %d..%d", cursor, latest.Iteration-3)
				cursor = latest.Iteration - 2
			}
			for cursor <= latest.Iteration && ctx.Err() == nil {
				if err := auditHeadTasks(ctx, b, dsn, bucket, w, cursor); err != nil {
					log.Printf("vr head arena iteration=%d: %v", cursor, err)
					break
				}
				cursor++
			}
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-ticker.C:
		}
	}
}

func auditHeadTasks(ctx context.Context, b *Broker, dsn, bucket string, w HeadWatch, iteration int) error {
	opt := HeadAuditOptions{Run: w.Run, Iteration: iteration, Blocks: w.Quick, Workers: w.Workers, Seed: w.Seed}
	options := []HeadAuditOptions{opt}
	if iteration%w.Every == 0 {
		opt.Tournament, opt.Blocks = true, w.Deep
		options = append(options, opt)
		if w.Reference.Run != "" {
			opt.Reference = w.Reference
			options = append(options, opt)
		}
	}
	for _, opt := range options {
		mode, ref := "hand", "fixed-grid-v1"
		if opt.Tournament {
			mode = "tournament"
		}
		if opt.Reference.Run != "" {
			ref = fmt.Sprintf("%s-i%05d", opt.Reference.Run, opt.Reference.Iteration)
		}
		path := filepath.Join(w.Directory, fmt.Sprintf("%s-i%05d-%s-%s-s%d-b%d.json",
			w.Run, iteration, mode, ref, opt.Seed, opt.Blocks))
		if _, err := os.Stat(path); err == nil {
			continue
		} else if !errors.Is(err, fs.ErrNotExist) {
			return err
		}
		deadline, done := context.WithTimeout(ctx, 10*time.Minute)
		report, err := AuditHeads(deadline, b, dsn, bucket, opt)
		done()
		if err != nil {
			return err
		}
		if err := saveAudit(path, report); err != nil && !errors.Is(err, fs.ErrExist) {
			return err
		}
		log.Printf("vr head arena iteration=%d metric=%s reference=%s report=%s", iteration, report.Metric, ref, path)
	}
	return nil
}

//go:embed head_arena.html
var headArenaPage []byte

// HeadArenaHandler reads reports only; it is not served by the trainer.
func HeadArenaHandler(run, dir string) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /{$}", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		_, _ = w.Write(headArenaPage)
	})
	mux.HandleFunc("GET /reports", func(w http.ResponseWriter, _ *http.Request) {
		out := []HeadAuditReport{}
		entries, _ := os.ReadDir(dir) // The directory may not exist on the first request.
		for i := len(entries) - 1; i >= 0 && len(out) < 384; i-- {
			e := entries[i]
			name := e.Name()
			if !e.Type().IsRegular() || !strings.HasPrefix(name, run+"-i") || filepath.Ext(name) != ".json" {
				continue
			}
			f, err := os.Open(filepath.Join(dir, name))
			if err != nil {
				continue
			}
			var report HeadAuditReport
			err = json.NewDecoder(io.LimitReader(f, 32768)).Decode(&report)
			f.Close()
			if err == nil && report.Protocol == HeadAuditProtocol && report.Run == run && len(report.Formats) == 3 {
				out = append(out, report)
			}
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(out)
	})
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-store")
		w.Header().Set("X-Content-Type-Options", "nosniff")
		mux.ServeHTTP(w, r)
	})
}
