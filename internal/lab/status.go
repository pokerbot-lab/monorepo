package lab

import (
	"context"
	_ "embed"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"sync"
	"time"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/traverse"
	"pokerlab/internal/wire"

	"github.com/coder/websocket"
)

//go:embed dashboard.html
var dashboard []byte

type LossPoint struct {
	Iteration int     `json:"iteration"`
	Head      string  `json:"head"`
	Step      int32   `json:"step"`
	Loss      float64 `json:"loss"`
}

type Generation struct {
	Iteration         int                      `json:"iteration"`
	Continuation      string                   `json:"continuation"`
	Advantage         *wire.Trained            `json:"advantage"`
	Policy            *wire.Trained            `json:"policy"`
	PolicyValidation  *PolicyValidation        `json:"policy_validation,omitempty"`
	TeacherGate       *TeacherGateReport       `json:"teacher_gate,omitempty"`
	TrainingOpponents *TrainingOpponentsReport `json:"training_opponents,omitempty"`
	Value             *ValueReport             `json:"value,omitempty"`
	League            *LeagueReport            `json:"league,omitempty"`
	Population        *PopulationReport        `json:"population,omitempty"`
	Crossover         *CrossoverReport         `json:"policy_crossover,omitempty"`
	River             *RiverReport             `json:"river,omitempty"`
	RiverAudit        *RiverAuditReport        `json:"river_audit,omitempty"`
	Results           []cfr.Score              `json:"results"`
	Promoted          bool                     `json:"promoted"`
	RegretShards      []string                 `json:"regret_shards"`
	StrategyShards    []string                 `json:"strategy_shards"`
	DatasetStages     []DatasetStage           `json:"dataset_stages,omitempty"`
}

type Probe struct {
	Cache       bool         `json:"cache"`
	Seconds     float64      `json:"seconds"`
	Nodes       uint64       `json:"nodes"`
	NodesPerSec float64      `json:"nodes_per_second"`
	Wins        [3]int       `json:"wins"`
	Inference   neural.Stats `json:"inference"`
}

type Status struct {
	Storage              string          `json:"storage"`
	ArtifactStorage      string          `json:"artifact_storage"`
	WorkerTransport      string          `json:"worker_transport"`
	Resumed              bool            `json:"resumed,omitempty"`
	ReusedTasks          uint64          `json:"reused_tasks,omitempty"`
	RecoveredGenerations int             `json:"recovered_generations,omitempty"`
	Run                  string          `json:"run"`
	Stage                string          `json:"stage"`
	Detail               string          `json:"detail"`
	Device               string          `json:"device"`
	Traverser            string          `json:"traverser"`
	Traversal            *traverse.Stats `json:"traversal,omitempty"`
	Iteration            int             `json:"iteration"`
	Iterations           int             `json:"iterations"`
	StartedAt            time.Time       `json:"started_at"`
	Elapsed              float64         `json:"elapsed_seconds"`
	Unit                 string          `json:"unit"`
	Done                 int             `json:"done"`
	Total                int             `json:"total"`
	Nodes                uint64          `json:"nodes"`
	NodesPerSec          float64         `json:"nodes_per_second"`
	Examples             uint64          `json:"examples"`
	Tournaments          uint64          `json:"completed_tournaments"`
	Inference            neural.Stats    `json:"inference"`
	History              []Generation    `json:"models"`
	Losses               []LossPoint     `json:"losses"`
	Probes               []Probe         `json:"cache_probes,omitempty"`
	Error                string          `json:"error,omitempty"`
}

type Monitor struct {
	mu        sync.Mutex
	view      Status
	since     time.Time
	stopped   time.Time
	counts    *cfr.Counters
	batcher   *neural.Batcher
	traversal *traverse.Server
}

func NewMonitor(run string, iterations int, batcher *neural.Batcher) *Monitor {
	t := time.Now()
	return &Monitor{view: Status{Run: run, Iterations: iterations, StartedAt: t, Storage: "filesystem",
		ArtifactStorage: "filesystem", WorkerTransport: "loopback"}, since: t, batcher: batcher}
}

func (m *Monitor) SetArtifactStorage(storage string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.view.ArtifactStorage = storage
}

func (m *Monitor) SetLedger(resumed bool, created time.Time, generations int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.view.Storage, m.view.Resumed, m.view.RecoveredGenerations = "postgres", resumed, generations
	if !created.IsZero() {
		m.view.StartedAt = created
	}
}

func (m *Monitor) ReuseTask() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.view.ReusedTasks++
}

func (m *Monitor) reusedTasks() uint64 {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.view.ReusedTasks
}

func (m *Monitor) Stage(it int, name, detail, unit string, total int, counters *cfr.Counters) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.view.Stage, m.view.Detail, m.view.Unit = name, detail, unit
	m.view.Total, m.view.Done, m.view.Iteration = total, 0, it
	m.since, m.counts = time.Now(), counters
}

func (m *Monitor) Device(device string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.view.Device = device
}

func (m *Monitor) SetTraverser(mode string, server *traverse.Server) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.view.Traverser, m.traversal = mode, server
}

func (m *Monitor) Loss(head string, p *wire.Progress) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.view.Done = int(p.Step)
	m.view.Losses = append(m.view.Losses, LossPoint{m.view.Iteration, head, p.Step, p.Loss})
	if len(m.view.Losses) > 2048 {
		m.view.Losses = append([]LossPoint(nil), m.view.Losses[len(m.view.Losses)-2048:]...)
	}
}

func (m *Monitor) Add(g Generation) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.view.History = append(m.view.History, g)
}

func (m *Monitor) AddProbe(p Probe) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.view.Probes = append(m.view.Probes, p)
}

func (m *Monitor) Finish(err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.stopped = time.Now()
	m.counts = nil
	m.view.Stage, m.view.Detail = "complete", "Run finished"
	if err != nil {
		m.view.Stage, m.view.Detail, m.view.Error = "failed", "Run interrupted", err.Error()
	}
}

func (m *Monitor) Snapshot() Status {
	m.mu.Lock()
	defer m.mu.Unlock()
	v := m.view
	now := time.Now()
	if !m.stopped.IsZero() {
		now = m.stopped
	}
	v.Elapsed = now.Sub(v.StartedAt).Seconds()
	if c := m.counts; c != nil {
		v.Done = int(c.Roots.Load())
		if v.Unit == "shards" {
			v.Done = int(c.Shards.Load())
		}
		v.Nodes, v.Examples, v.Tournaments = c.Nodes.Load(), c.Examples.Load(), c.Games.Load()
		v.NodesPerSec = float64(v.Nodes) / max(0.001, now.Sub(m.since).Seconds())
	}
	v.Inference = m.batcher.Stats()
	if m.traversal != nil {
		x := m.traversal.Stats()
		v.Traversal = &x
	}
	v.History = append([]Generation(nil), v.History...)
	v.Losses = append([]LossPoint(nil), v.Losses...)
	v.Probes = append([]Probe(nil), v.Probes...)
	return v
}

func (m *Monitor) HTTP() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /{$}", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		_, _ = w.Write(dashboard)
	})
	mux.HandleFunc("GET /api/status", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(m.Snapshot())
	})
	mux.HandleFunc("GET /ws", func(w http.ResponseWriter, r *http.Request) {
		ws, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer ws.CloseNow()
		ctx := ws.CloseRead(r.Context())
		tick := time.NewTicker(time.Second)
		defer tick.Stop()
		for {
			msg, err := json.Marshal(m.Snapshot())
			if err != nil {
				return
			}
			write, cancel := context.WithTimeout(ctx, 3*time.Second)
			err = ws.Write(write, websocket.MessageText, msg)
			cancel()
			if err != nil {
				return
			}
			select {
			case <-tick.C:
			case <-ctx.Done():
				return
			}
		}
	})
	return mux
}

func writeJSON(path string, value any) error {
	f, err := os.CreateTemp(filepath.Dir(path), ".manifest-*.tmp")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	defer f.Close()
	enc := json.NewEncoder(f)
	enc.SetIndent("", "  ")
	if err := enc.Encode(value); err != nil {
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(f.Name(), path)
}
