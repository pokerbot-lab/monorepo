package lab

import (
	"cmp"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"slices"
	"strconv"
	"strings"

	"pokerlab/internal/wire"
)

var monitorActions = [...]string{"fold", "check", "call", "min_raise", "half_pot", "pot", "all_in",
	"third_pot", "two_thirds_pot", "three_quarters_or_open_2_5bb", "one_and_half_pot"}
var monitorStreets = [...]string{"preflop", "flop", "turn", "river"}

type monitorAccuracy struct {
	Metric       string   `json:"metric"`
	Observations int      `json:"observations"`
	Eligible     int      `json:"eligible"`
	Correct      int      `json:"correct"`
	LossMetric   string   `json:"loss_metric"`
	Loss         *float64 `json:"validation_loss,omitempty"`
}

type MonitorActionGroup struct {
	Format        string                       `json:"format"`
	Street        string                       `json:"street"`
	Source        string                       `json:"source"`
	Decisions     uint64                       `json:"decisions"`
	Actions       [len(monitorActions)]float64 `json:"actions"` // Probability mass or actual counts.
	Opportunities [len(monitorActions)]uint64  `json:"opportunities"`
}

type ModelObservation struct {
	Line     string               `json:"line"`
	Head     string               `json:"head"`
	Accuracy *monitorAccuracy     `json:"accuracy,omitempty"`
	Actions  []MonitorActionGroup `json:"actions,omitempty"`
}

type modelSignalKey struct{ line, head string }

type ModelSignal struct {
	Line                string                  `json:"line"`
	Head                string                  `json:"head"`
	Iteration           int                     `json:"iteration"`
	ValidationIteration int                     `json:"validation_iteration,omitempty"`
	Step                int32                   `json:"step,omitempty"`
	Steps               int32                   `json:"steps,omitempty"`
	Loss                *float64                `json:"loss,omitempty"`
	Rows                int64                   `json:"rows,omitempty"`
	PeakAllocated       uint64                  `json:"peak_allocated_bytes,omitempty"`
	PeakReserved        uint64                  `json:"peak_reserved_bytes,omitempty"`
	Accuracy            *monitorAccuracy        `json:"accuracy,omitempty"`
	Actions             []MonitorActionGroup    `json:"actions,omitempty"`
	ThreeMaxReplay      *wire.ThreeMaxReplay    `json:"three_max_replay,omitempty"`
	FitCoverage         *wire.FitCoverageReplay `json:"fit_coverage,omitempty"`
	EffectiveBatchSize  int                     `json:"effective_batch_size,omitempty"`
}

func validLoss(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }

func fitLine(label string) string {
	_, after, ok := strings.Cut(label, "-learner-")
	if ok {
		slot, _, ok := strings.Cut(after, "-")
		if v, err := strconv.Atoi(slot); ok && err == nil && v >= 0 && v < 5 {
			return fmt.Sprintf("line-%02d", v)
		}
	}
	return "single"
}

func (m *Monitor) setArm(arm string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if arm != "" {
		m.view.Arm = arm
	}
}

// m.mu is already held. Generations and their receipts are immutable after Add.
func (m *Monitor) recordGenerationSignals(g Generation) {
	put := func(line, head string, t *wire.Trained) {
		if t == nil {
			return
		}
		k := modelSignalKey{line, head}
		s := m.models[k]
		if s.Iteration != g.Iteration {
			s.Step, s.Steps = 0, 0 // Archived receipts have no intermediate steps.
		}
		loss := t.GetLoss()
		s.Line, s.Head, s.Iteration, s.Loss = line, head, g.Iteration, &loss
		s.Rows = t.GetExamples()
		s.ThreeMaxReplay = t.GetThreeMaxReplay()
		s.FitCoverage = t.GetFitCoverage()
		s.EffectiveBatchSize = int(t.GetAdvantageMicrobatches()) * DirectAdvantageBatch
		s.PeakAllocated = t.GetCudaMemory().GetPeakAllocatedBytes()
		s.PeakReserved = t.GetCudaMemory().GetPeakReservedBytes()
		s.Actions, s.Accuracy, s.ValidationIteration = nil, nil, g.Iteration
		m.models[k] = s
	}
	if g.Population == nil {
		put("single", "advantage", g.Advantage)
		put("single", "policy", g.Policy)
		return
	}
	for _, c := range g.Population.Candidates {
		if c == nil || c.Member == nil {
			continue
		}
		p := c.Member
		line := p.Lineage
		if line == "" {
			path := strings.TrimPrefix(p.ID, fmt.Sprintf("p%04d-", g.Iteration))
			line = "candidate-" + path
		}
		put(line, "advantage", p.Advantage)
		put(line, "policy", p.Policy)
	}
	for _, observation := range g.Population.Monitoring {
		key := modelSignalKey{observation.Line, observation.Head}
		if x, ok := m.models[key]; ok {
			x.Accuracy, x.Actions = observation.Accuracy, observation.Actions
			m.models[key] = x
		}
	}
}

type monitorLive struct {
	Status
	Instance         string `json:"instance"`
	Committed        int    `json:"committed"`
	FitCursor        uint64 `json:"fit_cursor"`
	CoverageRevision int    `json:"coverage_revision"`
	ActionsThrough   int    `json:"actions_through"`
	DecisionRevision uint64 `json:"decision_revision"`
}

func (m *Monitor) live() monitorLive {
	m.mu.Lock()
	defer m.mu.Unlock()
	var committed int
	if n := len(m.view.History); n > 0 {
		committed = m.view.History[n-1].Iteration
	}
	var revision int
	if m.coverage != nil {
		revision = m.coverage.revision()
	}
	return monitorLive{Status: m.snapshotLocked(false), Instance: m.instance, Committed: committed,
		FitCursor: m.lossSeq, CoverageRevision: revision, ActionsThrough: committed, DecisionRevision: m.decisions.revision()}
}

func (m *Monitor) signals() []ModelSignal {
	m.mu.Lock()
	defer m.mu.Unlock()
	result := make([]ModelSignal, 0, len(m.models))
	for _, s := range m.models {
		result = append(result, s)
	}
	slices.SortFunc(result, func(a, b ModelSignal) int {
		return cmp.Or(cmp.Compare(a.Line, b.Line), cmp.Compare(a.Head, b.Head))
	})
	return result
}

func sendMonitorJSON(w http.ResponseWriter, value any) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	_ = json.NewEncoder(w).Encode(value)
}

func monitorQuery(r *http.Request, key string, fallback, low, high int) (int, error) {
	value := r.URL.Query().Get(key)
	if value == "" {
		return fallback, nil
	}
	n, err := strconv.Atoi(value)
	if err != nil || n < low || n > high {
		return 0, fmt.Errorf("%s must be in [%d,%d]", key, low, high)
	}
	return n, nil
}

func (m *Monitor) installMonitoringAPI(mux *http.ServeMux) {
	mux.HandleFunc("GET /api/v1/live", func(w http.ResponseWriter, _ *http.Request) { sendMonitorJSON(w, m.live()) })
	mux.HandleFunc("GET /api/v1/stream", func(w http.ResponseWriter, r *http.Request) {
		serveMonitorWS(w, r, func() any { return m.live() })
	})
	mux.HandleFunc("GET /api/v1/models", func(w http.ResponseWriter, _ *http.Request) {
		sendMonitorJSON(w, struct {
			Models  []ModelSignal `json:"models"`
			Actions []string      `json:"action_order"`
		}{m.signals(), monitorActions[:]})
	})
	mux.HandleFunc("GET /api/v1/fits", m.fits)
	mux.HandleFunc("GET /api/v1/actions", m.actionHistory)
	mux.HandleFunc("GET /api/v1/decision-audits", m.decisionHistory)
	mux.HandleFunc("GET /api/v1/generations", m.generations)
	mux.HandleFunc("GET /api/v1/generations/{iteration}", m.generation)
	mux.HandleFunc("GET /api/v1/traversal", func(w http.ResponseWriter, _ *http.Request) {
		reports := []traversalCoverage{}
		if m.coverage != nil {
			reports = m.coverage.list()
		}
		sendMonitorJSON(w, struct {
			Generations []traversalCoverage `json:"generations"`
		}{reports})
	})
	mux.HandleFunc("GET /metrics", m.serveMetrics)
}

type actionHistoryModel struct {
	Line   string               `json:"line"`
	Head   string               `json:"head"`
	Groups []MonitorActionGroup `json:"groups,omitempty"`
}

type actionHistoryGeneration struct {
	Iteration int                  `json:"iteration"`
	Models    []actionHistoryModel `json:"models"`
}

func (m *Monitor) actionHistory(w http.ResponseWriter, _ *http.Request) {
	m.mu.Lock()
	history := slices.Clone(m.view.History)
	m.mu.Unlock()
	generations := make([]actionHistoryGeneration, 0, len(history))
	for _, g := range history {
		point := actionHistoryGeneration{Iteration: g.Iteration, Models: []actionHistoryModel{}}
		if g.Population != nil {
			for _, obs := range g.Population.Monitoring {
				point.Models = append(point.Models, actionHistoryModel{obs.Line, obs.Head, obs.Actions})
			}
		}
		generations = append(generations, point)
	}
	sendMonitorJSON(w, struct {
		Generations []actionHistoryGeneration `json:"generations"`
	}{generations})
}

func (m *Monitor) fits(w http.ResponseWriter, r *http.Request) {
	limit, err := monitorQuery(r, "limit", 128, 1, 256)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	var after uint64
	hasAfter := r.URL.Query().Has("after")
	if hasAfter {
		after, err = strconv.ParseUint(r.URL.Query().Get("after"), 10, 64)
		if err != nil {
			http.Error(w, "invalid cursor", http.StatusBadRequest)
			return
		}
	}
	head, line := r.URL.Query().Get("head"), r.URL.Query().Get("line")
	points := make([]LossPoint, 0, limit)
	m.mu.Lock()
	newest := m.lossSeq
	reset := hasAfter && (after > newest || len(m.view.Losses) > 0 && after < m.view.Losses[0].Sequence-1)
	if reset {
		hasAfter, after = false, 0
	}
	var more bool
	var cursor uint64
	if hasAfter {
		for _, point := range m.view.Losses {
			if point.Sequence > after && (head == "" || point.Network == head) && (line == "" || point.Line == line) {
				if len(points) == limit {
					more = true
					break
				}
				points = append(points, point)
			}
		}
	} else {
		for i := len(m.view.Losses) - 1; i >= 0 && len(points) < limit; i-- {
			point := m.view.Losses[i]
			if (head == "" || point.Network == head) && (line == "" || point.Line == line) {
				points = append(points, point)
			}
		}
		slices.Reverse(points)
	}
	cursor = newest
	if more {
		cursor = points[len(points)-1].Sequence
	}
	m.mu.Unlock()
	sendMonitorJSON(w, struct {
		Points []LossPoint `json:"points"`
		Cursor uint64      `json:"cursor"`
		Reset  bool        `json:"reset"`
		More   bool        `json:"more"`
	}{points, cursor, reset, more})
}

type monitorGeneration struct {
	Iteration int     `json:"iteration"`
	Lines     int     `json:"lines"`
	Leaves    uint64  `json:"settled_leaves"`
	Rows      uint64  `json:"regret_rows"`
	Seconds   float64 `json:"regret_seconds"`
	Arenas    int     `json:"arena_results"`
}

func generationSummary(g Generation) monitorGeneration {
	s := monitorGeneration{Iteration: g.Iteration, Lines: 1, Arenas: len(g.Results)}
	if p := g.Population; p != nil {
		s.Lines, s.Seconds = len(p.Candidates), p.RegretSeconds
		if p.MatchedArena != nil {
			for _, line := range p.MatchedArena.Lines {
				s.Arenas += len(line.Lineups)
			}
		}
		for _, c := range p.Candidates {
			if c == nil || c.Member == nil {
				continue
			}
			s.Arenas += len(c.Results)
			for _, x := range c.Member.Stages {
				if x.Kind == "regret" {
					s.Rows += x.Examples
					if x.MatchedHand != nil {
						s.Leaves += x.MatchedHand.Settled
					} else if x.ChipRegret != nil {
						s.Leaves += x.ChipRegret.Settled
					}
				}
			}
		}
	}
	return s
}

func (m *Monitor) generations(w http.ResponseWriter, r *http.Request) {
	limit, err := monitorQuery(r, "limit", 12, 1, 50)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	before, err := monitorQuery(r, "before", 0, 1, 1<<30)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	m.mu.Lock()
	page := make([]Generation, 0, limit)
	for i := len(m.view.History) - 1; i >= 0 && len(page) < limit; i-- {
		if g := m.view.History[i]; before == 0 || g.Iteration < before {
			page = append(page, g)
		}
	}
	m.mu.Unlock()
	points := make([]monitorGeneration, 0, len(page))
	for _, g := range page {
		points = append(points, generationSummary(g))
	}
	var next int
	if len(points) == limit && points[len(points)-1].Iteration > 1 {
		next = points[len(points)-1].Iteration
	}
	sendMonitorJSON(w, struct {
		Generations []monitorGeneration `json:"generations"`
		Before      int                 `json:"next_before,omitempty"`
	}{points, next})
}

func (m *Monitor) generation(w http.ResponseWriter, r *http.Request) {
	it, err := strconv.Atoi(r.PathValue("iteration"))
	if err != nil || it < 1 {
		http.Error(w, "invalid generation", http.StatusBadRequest)
		return
	}
	m.mu.Lock()
	var g Generation
	for _, x := range m.view.History {
		if x.Iteration == it {
			g = x
			break
		}
	}
	m.mu.Unlock()
	if g.Iteration == 0 {
		http.NotFound(w, r)
		return
	}
	sendMonitorJSON(w, g)
}
