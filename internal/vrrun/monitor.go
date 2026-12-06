package vrrun

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"
	"sync"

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
}

type ReplayProgress struct {
	Rows     int64 `json:"rows"`
	Capacity int64 `json:"capacity"`
}

type Status struct {
	Run         string                    `json:"run"`
	Phase       string                    `json:"phase"`
	Failure     string                    `json:"failure,omitempty"`
	Iteration   int                       `json:"iteration"`
	Config      int                       `json:"config_version"`
	Committed   int                       `json:"committed"`
	Total       int                       `json:"total"`
	Shard       vr.ShardReceipt           `json:"hand_rows"`
	QSeen       int64                     `json:"q_seen"`
	PiSeen      int64                     `json:"pi_seen"`
	PiEpoch     int                       `json:"pi_epoch,omitempty"`
	PiEpochSeen int64                     `json:"pi_epoch_seen,omitempty"`
	Replay      map[string]ReplayProgress `json:"replay"`
	Heads       map[string]HeadProgress   `json:"heads"`
	League      *LeagueStatus             `json:"league,omitempty"`
}

type LeagueStatus struct {
	Parent             string     `json:"parent"`
	SourceIteration    int        `json:"source_iteration"`
	Exploration        [3]float64 `json:"exploration"`
	AttemptsPerLearner int        `json:"attempts_per_learner,omitempty"`
	AdvantagePasses    [2]int     `json:"advantage_passes"`
	AdvantageISCap     float64    `json:"advantage_is_cap,omitempty"`
	RTargetCap         float64    `json:"r_target_cap,omitempty"`
	InstantWeightDecay float64    `json:"instant_weight_decay,omitempty"`
	CumulativeLR       float64    `json:"cumulative_lr"`
	InstantLR          float64    `json:"instant_lr"`
}

type Monitor struct {
	mu            sync.Mutex
	status        Status
	policyReports string
}

// LoadPolicyReportsFrom exposes the CPU auditor's precomputed reports.
func (m *Monitor) LoadPolicyReportsFrom(dir string) { m.policyReports = dir }

func NewMonitor(id string, total int) *Monitor {
	return &Monitor{status: Status{
		Run: id, Phase: "starting", Total: total, Heads: make(map[string]HeadProgress),
		Replay: make(map[string]ReplayProgress),
	}}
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
			p.League = &LeagueStatus{Parent: l.OriginRun, SourceIteration: l.Offset, Exploration: l.Exploration,
				AttemptsPerLearner: l.AttemptsPerLearner, AdvantagePasses: [2]int{e.R, e.Instant},
				AdvantageISCap: l.AdvantageISCap, RTargetCap: l.RTargetCap,
				InstantWeightDecay: plan.Optimizer.forRole("r").Decay, CumulativeLR: plan.Optimizer.rate("R"), InstantLR: plan.Optimizer.rate("r")}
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
			p.Shard.ExactTerminal[i] += row.ExactTerminal[i]
			p.Shard.ExactOpenShove[i] += row.ExactOpenShove[i]
		}
		p.Shard.ArchiveAttempts += row.ArchiveAttempts
	})
}

func (m *Monitor) progressEpochs(role string, v *vrwire.Progress, epochs int32) {
	var stepsPerEpoch int32
	if epochs > 0 {
		stepsPerEpoch = v.Steps / epochs
	}
	m.update(func(p *Status) {
		h := HeadProgress{Step: v.Step, Steps: v.Steps, Loss: v.Loss, Batch: v.Batch,
			MicroBatch: v.Microbatch, GradNorm: v.GradNorm, Clipped: v.Clipped, Epochs: epochs}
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
	if g.PiReplay != nil && g.PiReplay.FeatureEpoch > 0 {
		p.PiEpoch, p.PiEpochSeen = g.PiReplay.FeatureEpoch, g.PiSeen-g.PiReplay.LifetimeAtReset
	}

}

func (m *Monitor) replay(g Generation) {
	m.update(func(p *Status) { replayProgress(p, g) })
}

func (m *Monitor) commit(g Generation) {
	m.update(func(p *Status) {
		p.Committed, p.QSeen, p.PiSeen = g.Iteration, g.QSeen, g.PiSeen
		replayProgress(p, g)
	})
}

func (m *Monitor) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /{$}", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		_, _ = w.Write(adminPage)
	})
	mux.HandleFunc("GET /status", func(w http.ResponseWriter, r *http.Request) {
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
		names := leagueBaseRoles[:]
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

				}
				if v.Step > 0 {
					fmt.Fprintf(w, "pokerlab_vr_fit_clipped_fraction%s %.12g\n", label, float64(v.Clipped)/float64(v.Step))
				}
			}
		}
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
