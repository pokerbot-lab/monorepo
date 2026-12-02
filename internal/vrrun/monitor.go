package vrrun

import (
	"context"
	_ "embed"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"sync"
	"time"

	"pokerlab/internal/ledger"
	"pokerlab/internal/vr"
	"pokerlab/internal/vrwire"
)

//go:embed admin.html
var adminPage []byte

type HeadProgress struct {
	Step       int32   `json:"step"`
	Steps      int32   `json:"steps"`
	Loss       float64 `json:"loss"`
	Batch      int32   `json:"batch,omitempty"`
	MicroBatch int32   `json:"microbatch,omitempty"`
}

type Status struct {
	Run       string                  `json:"run"`
	Phase     string                  `json:"phase"`
	Failure   string                  `json:"failure,omitempty"`
	Iteration int                     `json:"iteration"`
	Config    int                     `json:"config_version"`
	Committed int                     `json:"committed"`
	Total     int                     `json:"total"`
	Shard     vr.ShardReceipt         `json:"hand_rows"`
	QSeen     int64                   `json:"q_seen"`
	PiSeen    int64                   `json:"pi_seen"`
	Heads     map[string]HeadProgress `json:"heads"`
	Archives  map[int]string          `json:"archives"` // iteration -> portable SHA
}

type Monitor struct {
	mu          sync.Mutex
	status      Status
	audits      string
	archiveDSN  string
	archiveRead time.Time
}

// LoadArchivesFrom includes manual policy publications in web views without
// acquiring the trainer's ledger lock or altering the training state.
func (m *Monitor) LoadArchivesFrom(dsn string) { m.archiveDSN = dsn }

func (m *Monitor) refreshArchives(ctx context.Context) {
	if m.archiveDSN == "" {
		return
	}
	m.mu.Lock()
	if time.Since(m.archiveRead) < 15*time.Second {
		m.mu.Unlock()
		return
	}
	m.archiveRead = time.Now()
	id := m.status.Run
	m.mu.Unlock()
	ctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	rows, err := ledger.ReadVRArchives(ctx, m.archiveDSN, id, vr.Protocol)
	if err == nil {
		m.update(func(s *Status) {
			for _, row := range rows {
				s.Archives[row.Iteration] = row.SHA256
			}
		})
	}
}

func NewMonitor(id string, total int, auditReports string) *Monitor {
	return &Monitor{status: Status{
		Run: id, Phase: "starting", Total: total, Heads: make(map[string]HeadProgress), Archives: make(map[int]string),
	}, audits: auditReports}
}

func (m *Monitor) update(f func(*Status)) {
	if m == nil {
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	f(&m.status)
}

func (m *Monitor) phase(s string) {
	m.update(func(p *Status) { p.Phase = s })
}

func (m *Monitor) begin(i, config int) {
	m.update(func(p *Status) {
		p.Iteration, p.Config, p.Shard = i, config, vr.ShardReceipt{}
		clear(p.Heads)
	})
}

func (m *Monitor) shard(row vr.ShardReceipt) {
	m.update(func(p *Status) {
		p.Shard.Episodes += row.Episodes
		p.Shard.Decisions += row.Decisions
		p.Shard.Forced += row.Forced
		p.Shard.Aborted += row.Aborted
		p.Shard.Backfill += row.Backfill
		p.Shard.Advantage += row.Advantage
		p.Shard.Strategy += row.Strategy
	})
}

func (m *Monitor) progress(role string, v *vrwire.Progress) {
	m.update(func(p *Status) {
		p.Heads[role] = HeadProgress{v.Step, v.Steps, v.Loss, v.Batch, v.Microbatch}
	})
}

func (m *Monitor) commit(g Generation) {
	m.update(func(p *Status) {
		p.Committed, p.QSeen, p.PiSeen = g.Iteration, g.QSeen, g.PiSeen
		if g.Policy != nil {
			p.Archives[g.Iteration] = g.Policy.Digest
		}
	})
}

func (m *Monitor) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /{$}", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		_, _ = w.Write(adminPage)
	})
	mux.HandleFunc("GET /status", func(w http.ResponseWriter, r *http.Request) {
		m.refreshArchives(r.Context())
		m.mu.Lock()
		defer m.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(m.status)
	})
	mux.HandleFunc("GET /metrics", func(w http.ResponseWriter, r *http.Request) {
		m.mu.Lock()
		defer m.mu.Unlock()
		w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
		p := m.status
		gauge := func(name string, value int64) {
			fmt.Fprintf(w, "pokerlab_vr_%s{run=%s} %d\n", name, strconv.Quote(p.Run), value)
		}
		gauge("iterations_committed", int64(p.Committed))
		gauge("iterations_target", int64(p.Total))
		gauge("iteration", int64(p.Iteration))
		gauge("config_version", int64(p.Config))
		gauge("iteration_hands", int64(p.Shard.Episodes))
		gauge("iteration_decisions", int64(p.Shard.Decisions))
		gauge("iteration_aborted_hands", int64(p.Shard.Aborted))
		gauge("iteration_protected_backfills", int64(p.Shard.Backfill))
		gauge("q_seen", p.QSeen)
		gauge("pi_seen", p.PiSeen)
		for _, role := range roles {
			if v, ok := p.Heads[role]; ok {
				fmt.Fprintf(w, "pokerlab_vr_fit_steps{run=%s,head=%q} %d\n", strconv.Quote(p.Run), role, v.Step)
				fmt.Fprintf(w, "pokerlab_vr_fit_batch{run=%s,head=%q} %d\n", strconv.Quote(p.Run), role, v.Batch)
				fmt.Fprintf(w, "pokerlab_vr_fit_loss{run=%s,head=%q} %.12g\n", strconv.Quote(p.Run), role, v.Loss)
			}
		}
	})
	mux.HandleFunc("GET /evaluations", func(w http.ResponseWriter, r *http.Request) {
		m.refreshArchives(r.Context())
		reports := m.reports()
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(reports)
	})
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-store")
		w.Header().Set("X-Content-Type-Options", "nosniff")
		mux.ServeHTTP(w, r)
	})
}

func (m *Monitor) reports() []AuditReport {
	out := []AuditReport{}
	if m.audits == "" {
		return out
	}
	entries, err := os.ReadDir(m.audits)
	if err != nil {
		return out
	}
	m.mu.Lock()
	id := m.status.Run
	archive := make(map[int]string, len(m.status.Archives))
	for i, v := range m.status.Archives {
		archive[i] = v
	}
	m.mu.Unlock()
	for _, entry := range entries {
		if !entry.Type().IsRegular() || filepath.Ext(entry.Name()) != ".json" {
			continue
		}
		f, err := os.Open(filepath.Join(m.audits, entry.Name()))
		if err != nil {
			continue
		}
		var row AuditReport
		err = json.NewDecoder(io.LimitReader(f, 32768)).Decode(&row)
		f.Close()
		if err == nil && row.Protocol == AuditProtocol && row.Candidate.Run == id && row.Candidate.SHA256 != "" &&
			archive[row.Candidate.Iteration] == row.Candidate.SHA256 && len(row.Formats) == 3 {
			out = append(out, row)
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Candidate.Iteration > out[j].Candidate.Iteration })
	return out
}
