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
	"pokerlab/internal/vrwire"
)

type HeadWatch struct {
	Run, Directory                    string
	PolicyReports                     string
	From, Workers, Quick, Deep, Every int
	Seed                              uint64
	Reference                         SnapshotID
	References                        []SnapshotID
	league                            bool
}

func (w HeadWatch) agents() []int {
	if w.league {
		return []int{1, 2, 3}
	}
	return []int{0}
}

func agentSuffix(agent int) string {
	if agent == 0 {
		return ""
	}
	return fmt.Sprintf("-a%d", agent)
}

// WatchHeads is intentionally independent of training services and locks.
// Recover the live backlog on restart without asking the trainer to retain
// weights longer or to wait for an audit.
func WatchHeads(ctx context.Context, b *Broker, dsn, bucket string, w HeadWatch) error {
	if !runIDPattern.MatchString(w.Run) || dsn == "" || w.Directory == "" || w.From < 1 ||
		w.Workers < 1 || w.Workers > 1024 || w.Quick < 2 || w.Quick > 100000 ||
		w.Deep < 2 || w.Deep > 100000 || w.Every < 1 ||
		(w.Reference.Run != "" && !strings.HasPrefix(w.Reference.Run, "bot:")) != (w.Reference.Iteration > 0) {
		return fmt.Errorf("invalid head watch configuration")
	}
	for _, ref := range w.References {
		if ref.Run == "" || !strings.HasPrefix(ref.Run, "bot:") && ref.Iteration <= 0 {
			return fmt.Errorf("invalid head watch reference")
		}
		if _, ok := vr.BotKind(ref.Run); !ok && !strings.HasPrefix(ref.Run, "bot:") {
			return fmt.Errorf("unknown head watch reference")
		}
	}
	if err := os.MkdirAll(w.Directory, 0700); err != nil {
		return err
	}
	if w.PolicyReports != "" {
		if err := os.MkdirAll(w.PolicyReports, 0700); err != nil {
			return err
		}
	}
	log.Printf("vr head arena %s watching committed iterations from %d", w.Run, w.From)
	ticker := time.NewTicker(10 * time.Second)
	defer ticker.Stop()
	cursor, probeCursor := w.From, w.From
	var bank *probeBank
	for {
		latest, _, err := ledger.ReadGeneration(ctx, dsn, w.Run, vr.Protocol, 0)
		if err != nil {
			if ctx.Err() == nil {
				log.Printf("vr head arena has no readable commit: %v", err)
			}
		} else {
			var plan Plan
			if err := json.Unmarshal(latest.Options, &plan); err != nil {
				return err
			}
			w.league = plan.League.Offset != 0
			if w.PolicyReports != "" {
				probeCursor = max(probeCursor, latest.Iteration-2)
				for probeCursor <= latest.Iteration && ctx.Err() == nil {
					if err := recordPolicyProbe(ctx, b, dsn, bucket, w, probeCursor, &bank); err != nil {
						log.Printf("vr policy probe iteration=%d: %v", probeCursor, err)
						break // Retry independently; still run the existing arena.
					}
					probeCursor++
				}
			}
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

func recordPolicyProbe(ctx context.Context, b *Broker, dsn, bucket string, opt HeadWatch, iteration int, bank **probeBank) error {
	for _, agent := range opt.agents() {
		if err := recordLearnerProbe(ctx, b, dsn, bucket, opt, iteration, agent, bank); err != nil {
			return err
		}
	}
	return nil
}

func recordLearnerProbe(ctx context.Context, b *Broker, dsn, bucket string, opt HeadWatch, iteration, agent int, bank **probeBank) error {
	path := learnerPolicyReportPath(opt.PolicyReports, opt.Run, iteration, agent)
	if _, err := os.Stat(path); err == nil {
		return nil
	} else if !errors.Is(err, fs.ErrNotExist) {
		return err
	}
	ctx, cancel := context.WithTimeout(ctx, 45*time.Second)
	defer cancel()
	pair, err := readSealedLearner(ctx, dsn, bucket, opt.Run, iteration, agent)
	if err != nil {
		return err
	}
	if *bank == nil {
		*bank, err = buildProbeBank(ctx, pair.rules)
		if err != nil {
			return err
		}
	}
	w, err := b.Wait(ctx)
	if err != nil {
		return err
	}
	if _, err := w.call(ctx, &vrwire.Request{Job: &vrwire.Request_AuditLoad{AuditLoad: &pair.job}}, nil, nil); err != nil {
		return err
	}
	report, err := inspectPolicy(ctx, w, opt.Run, &pair.g, *bank, agent)
	if err != nil {
		return err
	}
	if err := saveAudit(path, report); err != nil && !errors.Is(err, fs.ErrExist) {
		return err
	}
	log.Printf("vr policy probe iteration=%d bank=%s report=%s", iteration, report.BankSHA[:12], path)
	return nil
}

func auditHeadTasks(ctx context.Context, b *Broker, dsn, bucket string, w HeadWatch, iteration int) error {
	for _, agent := range w.agents() {
		if err := auditLearnerTasks(ctx, b, dsn, bucket, w, iteration, agent); err != nil {
			return err
		}
	}
	return nil
}

func auditLearnerTasks(ctx context.Context, b *Broker, dsn, bucket string, w HeadWatch, iteration, agent int) error {
	opt := HeadAuditOptions{Run: w.Run, Iteration: iteration, Blocks: w.Quick, Workers: w.Workers, Seed: w.Seed, Agent: agent}
	options := []HeadAuditOptions{opt}
	if len(w.References) > 0 {
		// One cheap rotating bot per iteration; deep runs cover every bot.
		rotating := opt
		rotating.Reference = w.References[iteration%len(w.References)]
		options = append(options, rotating)
	}
	if iteration%w.Every == 0 {
		deep := opt
		deep.Tournament, deep.Blocks = true, w.Deep
		options = append(options, deep)
		for _, ref := range w.References {
			withRef := deep
			withRef.Reference = ref
			options = append(options, withRef)
		}
		if w.Reference.Run != "" {
			withRef := deep
			withRef.Reference = w.Reference
			options = append(options, withRef)
		}
	}
	for _, opt := range options {
		mode, ref := "hand", "fixed-grid-v1"
		if opt.Tournament {
			mode = "tournament"
		}
		if opt.Reference.Run != "" {
			if strings.HasPrefix(opt.Reference.Run, "bot:") {
				ref = opt.Reference.Run
			} else {
				ref = fmt.Sprintf("%s-i%05d", opt.Reference.Run, opt.Reference.Iteration)
			}
		}
		path := filepath.Join(w.Directory, fmt.Sprintf("%s-i%05d%s-%s-%s-s%d-b%d.json",
			w.Run, iteration, agentSuffix(agent), mode, ref, opt.Seed, opt.Blocks))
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
		w.Header().Set("X-Pokerlab-VR-Run", run)
		mux.ServeHTTP(w, r)
	})
}
