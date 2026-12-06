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
	GradNorm   float64 `json:"grad_norm"`
	Clipped    int32   `json:"clipped"`
	Epoch      int32   `json:"epoch,omitempty"`
	Epochs     int32   `json:"epochs,omitempty"`
	TailFifths int32   `json:"tail_epoch_fifths,omitempty"`
}

type ReplayProgress struct {
	Rows     int64 `json:"rows"`
	Capacity int64 `json:"capacity"`
}

type Status struct {
	Run       string                    `json:"run"`
	Phase     string                    `json:"phase"`
	Failure   string                    `json:"failure,omitempty"`
	Iteration int                       `json:"iteration"`
	Config    int                       `json:"config_version"`
	Committed int                       `json:"committed"`
	Total     int                       `json:"total"`
	Shard     vr.ShardReceipt           `json:"hand_rows"`
	QSeen     int64                     `json:"q_seen"`
	PiSeen    int64                     `json:"pi_seen"`
	Replay    map[string]ReplayProgress `json:"replay"`
	Heads     map[string]HeadProgress   `json:"heads"`
	Archives  map[int]string            `json:"archives"` // iteration -> portable SHA
	League    *LeagueStatus             `json:"league,omitempty"`
}

type LeagueStatus struct {
	Parent             string     `json:"parent"`
	SourceIteration    int        `json:"source_iteration"`
	Exploration        [3]float64 `json:"exploration"`
	AttemptsPerLearner int        `json:"attempts_per_learner,omitempty"`
	AdvantagePasses    [2]float64 `json:"advantage_passes"` // R and r, including an optional last partial pass.
	AdvantageISCap     float64    `json:"advantage_is_cap,omitempty"`
	RTargetCap         float64    `json:"r_target_cap,omitempty"`
	InstantWeightDecay float64    `json:"instant_weight_decay,omitempty"`
}

type Monitor struct {
	mu            sync.Mutex
	status        Status
	audits        string
	policyReports string
	archiveDSN    string
	archiveRead   time.Time
}

// LoadArchivesFrom includes manual policy publications in web views without
// acquiring the trainer's ledger lock or altering the training state.
func (m *Monitor) LoadArchivesFrom(dsn string) { m.archiveDSN = dsn }

// LoadPolicyReportsFrom exposes the CPU auditor's precomputed reports.
func (m *Monitor) LoadPolicyReportsFrom(dir string) { m.policyReports = dir }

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
		Replay: make(map[string]ReplayProgress),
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

func (m *Monitor) league(plan Plan) {
	l := plan.League
	if l.Offset != 0 {
		m.update(func(p *Status) {
			e := plan.AdvantageEpochs
			tail := float64(e.TailFifths) / 5
			p.League = &LeagueStatus{Parent: l.OriginRun, SourceIteration: l.Offset, Exploration: l.Exploration,
				AttemptsPerLearner: l.AttemptsPerLearner, AdvantagePasses: [2]float64{float64(e.R) + tail, float64(e.Instant) + tail},
				AdvantageISCap: l.AdvantageISCap, RTargetCap: l.RTargetCap,
				InstantWeightDecay: plan.Optimizer.forRole("r").Decay}
			p.Config = plan.Version
		})
	}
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
		for i := range row.LearnerAttempts {
			p.Shard.LearnerAttempts[i] += row.LearnerAttempts[i]
			p.Shard.LearnerAdvantage[i] += row.LearnerAdvantage[i]
		}
		p.Shard.ArchiveAttempts += row.ArchiveAttempts
	})
}

func (m *Monitor) progress(role string, v *vrwire.Progress) {
	m.progressEpochs(role, v, 0)
}

func (m *Monitor) progressEpochs(role string, v *vrwire.Progress, epochs int32) {
	var stepsPerEpoch int32
	if epochs > 0 {
		stepsPerEpoch = v.Steps / epochs
	}
	m.progressAdvantage(role, v, epochs, stepsPerEpoch, 0)
}

func (m *Monitor) progressAdvantage(role string, v *vrwire.Progress, epochs, stepsPerEpoch, tailFifths int32) {
	m.update(func(p *Status) {
		h := HeadProgress{Step: v.Step, Steps: v.Steps, Loss: v.Loss, Batch: v.Batch,
			MicroBatch: v.Microbatch, GradNorm: v.GradNorm, Clipped: v.Clipped, Epochs: epochs, TailFifths: tailFifths}
		if epochs > 0 && v.Step > 0 && stepsPerEpoch > 0 {
			h.Epoch = 1 + (v.Step-1)/stepsPerEpoch
		}
		p.Heads[role] = h
	})
}

func replayProgress(p *Status, g Generation) {
	r := g.Config.Recipe
	p.Replay["Q"] = ReplayProgress{min(g.QSeen, int64(r.QCapacity)), int64(r.QCapacity)}
	p.Replay["Pi"] = ReplayProgress{g.PiReplay.rows(g.PiSeen, r.PiCapacity), int64(r.PiCapacity)}
	if cap := int64(g.Config.AdvantageCapacity); cap > 0 {
		p.Replay["R"] = ReplayProgress{min(g.AdvantageSeen, cap), cap}
	}
}

func (m *Monitor) replay(g Generation) {
	m.update(func(p *Status) { replayProgress(p, g) })
}

func (m *Monitor) commit(g Generation) {
	m.update(func(p *Status) {
		p.Committed, p.QSeen, p.PiSeen = g.Iteration, g.QSeen, g.PiSeen
		replayProgress(p, g)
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
		gauge("iteration_advantage", int64(p.Shard.Advantage))
		gauge("iteration_strategy", int64(p.Shard.Strategy))
		gauge("iteration_aborted_hands", int64(p.Shard.Aborted))
		gauge("iteration_protected_backfills", int64(p.Shard.Backfill))
		gauge("q_seen", p.QSeen)
		gauge("pi_seen", p.PiSeen)
		names := roles[:]
		if p.League != nil {
			names = fittedRoles(Plan{League: LeaguePlan{Offset: p.League.SourceIteration}})
			gauge("league_parent_iteration", int64(p.League.SourceIteration))
			gauge("league_archive_attempts", int64(p.Shard.ArchiveAttempts))
			for i, eps := range p.League.Exploration {
				label := fmt.Sprintf("{run=%q,agent=%q}", p.Run, fmt.Sprintf("A%d", i+1))
				fmt.Fprintf(w, "pokerlab_vr_league_attempts%s %d\npokerlab_vr_league_advantage_rows%s %d\npokerlab_vr_league_epsilon%s %.12g\n",
					label, p.Shard.LearnerAttempts[i], label, p.Shard.LearnerAdvantage[i], label, eps)
				if p.League.AttemptsPerLearner > 0 {
					fmt.Fprintf(w, "pokerlab_vr_league_attempts_target%s %d\n", label, p.League.AttemptsPerLearner)
				}
			}
		}
		for _, role := range names {
			label := fmt.Sprintf("{run=%q,head=%q}", p.Run, role)
			if r, ok := p.Replay[role]; ok {
				fmt.Fprintf(w, "pokerlab_vr_replay_rows%s %d\npokerlab_vr_replay_capacity%s %d\n",
					label, r.Rows, label, r.Capacity)
			}
			if v, ok := p.Heads[role]; ok {
				active := 0
				if p.Phase == "fit "+role {
					active = 1
				}
				fmt.Fprintf(w, "pokerlab_vr_fit_active%s %d\n", label, active)
				fmt.Fprintf(w, "pokerlab_vr_fit_steps{run=%s,head=%q} %d\n", strconv.Quote(p.Run), role, v.Step)
				fmt.Fprintf(w, "pokerlab_vr_fit_batch{run=%s,head=%q} %d\n", strconv.Quote(p.Run), role, v.Batch)
				fmt.Fprintf(w, "pokerlab_vr_fit_loss{run=%s,head=%q} %.12g\n", strconv.Quote(p.Run), role, v.Loss)
				fmt.Fprintf(w, "pokerlab_vr_fit_steps_target%s %d\npokerlab_vr_fit_grad_norm%s %.12g\n",
					label, v.Steps, label, v.GradNorm)
				if v.Epochs > 0 {
					fmt.Fprintf(w, "pokerlab_vr_fit_epoch%s %d\npokerlab_vr_fit_epochs_target%s %d\n",
						label, v.Epoch, label, v.Epochs)
					if v.TailFifths > 0 {
						fmt.Fprintf(w, "pokerlab_vr_fit_final_epoch_fraction%s %.12g\n", label, float64(v.TailFifths)/5)
					}
				}
				if v.Step > 0 {
					fmt.Fprintf(w, "pokerlab_vr_fit_clipped_fraction%s %.12g\n", label, float64(v.Clipped)/float64(v.Step))
				}
			}
		}
	})
	mux.HandleFunc("GET /evaluations", func(w http.ResponseWriter, r *http.Request) {
		m.refreshArchives(r.Context())
		reports := m.reports()
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(reports)
	})
	mux.HandleFunc("GET /policy-diagnostics", func(w http.ResponseWriter, r *http.Request) {
		m.mu.Lock()
		run := m.status.Run
		m.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(readPolicyReports(m.policyReports, run))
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
