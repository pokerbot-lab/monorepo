package lab

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/coder/websocket"

	"pokerlab/internal/cfr"
	"pokerlab/internal/wire"
)

func monitorRecorder(m *Monitor, path string) *httptest.ResponseRecorder {
	w := httptest.NewRecorder()
	m.HTTP().ServeHTTP(w, httptest.NewRequest(http.MethodGet, path, nil))
	return w
}

func TestMonitorLiveAndBoundedHistory(t *testing.T) {
	m := NewMonitor("run-ui", 8, nil)
	for i := 1; i <= 5; i++ {
		m.Add(Generation{Iteration: i})
	}
	m.Stage(6, "train", "", "steps", 64, nil)
	for step := int32(1); step <= 4; step++ {
		m.Loss("p0006-learner-03-advantage", "advantage", &wire.Progress{Step: step, Steps: 64, Loss: .2})
	}
	server := httptest.NewServer(m.HTTP())
	defer server.Close()
	ws, _, err := websocket.Dial(t.Context(), strings.Replace(server.URL, "http:", "ws:", 1)+"/api/v1/stream", nil)
	if err != nil {
		t.Fatal(err)
	}
	defer ws.CloseNow()
	_, raw, err := ws.Read(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	var slim monitorLive
	if err := json.Unmarshal(raw, &slim); err != nil || slim.Committed != 5 || slim.FitCursor != 4 || slim.Iteration != 6 ||
		len(slim.History) != 0 || len(slim.Losses) != 0 {
		t.Fatalf("live message contained history or incorrect progress: %s (%v)", raw, err)
	}
	full := m.Snapshot()
	if len(full.History) != 5 || len(full.Losses) != 4 || full.Done != 4 {
		t.Fatalf("legacy status changed: %+v", full)
	}
	w := monitorRecorder(m, "/api/v1/generations?before=5&limit=2")
	var page struct {
		Generations []monitorGeneration `json:"generations"`
		Next        int                 `json:"next_before"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &page); err != nil || len(page.Generations) != 2 ||
		page.Generations[0].Iteration != 4 || page.Next != 3 {
		t.Fatalf("invalid generations page: %s", w.Body)
	}
	w = monitorRecorder(m, "/api/v1/fits?after=1&limit=2&head=advantage&line=line-03")
	var points struct {
		Points []LossPoint `json:"points"`
		More   bool        `json:"more"`
		Cursor uint64      `json:"cursor"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &points); err != nil || len(points.Points) != 2 || !points.More ||
		points.Cursor != 3 || points.Points[0].Sequence != 2 {
		t.Fatalf("invalid fit cursor: %s", w.Body)
	}
	if monitorRecorder(m, "/api/v1/generations?limit=1000").Code != http.StatusBadRequest ||
		monitorRecorder(m, "/api/v1/generations/6").Code != http.StatusNotFound {
		t.Fatal("pagination accepted unbounded or unavailable history")
	}
}

func TestMonitorActionMassMetrics(t *testing.T) {
	var expected, sampled monitorActionSet
	expected.add(3, 0, 0, 0b110, cfr.Distribution{1: .75, 2: .25})
	expected.add(3, 0, 20, 0b111, cfr.Distribution{0: .25, 1: .5, 2: .25})
	sampled.add(3, 1, 10, 0b11, cfr.Distribution{1: 1})
	groups := expected.groups("expected")
	g := groups[0]
	if len(groups) != 1 || g.Decisions != 2 || g.Actions != [len(monitorActions)]float64{.25, .75, .5, .5} ||
		g.Opportunities != [len(monitorActions)]uint64{1, 1, 1, 2} || g.Format != "3max" || g.Street != "preflop" {
		t.Fatalf("check, call and min-raise were not separated: %+v", groups)
	}
	if a := sampled.groups("sampled")[0]; a.Actions[2] != 1 || a.Source != "sampled" {
		t.Fatalf("bad sampled action: %+v", a)
	}
	m := NewMonitor("run-ui", 8, nil)
	trained := &wire.Trained{Loss: .4}
	m.Add(Generation{Iteration: 4, Population: &PopulationReport{
		Candidates: []*PopulationCandidate{{Member: &PopulationMember{Lineage: "line-00", Policy: trained}}},
		Monitoring: []ModelObservation{
			{Line: "line-00", Head: "policy", Actions: groups, Accuracy: &monitorAccuracy{Metric: "teacher_action_top1", Eligible: 2, Correct: 1}},
		},
	}})
	w := monitorRecorder(m, "/metrics")
	if got := w.Body.String(); !strings.Contains(got, `pokerlab_accuracy{run="run-ui",arm="legacy",run_source="live",line="line-00",head="policy",metric="teacher_action_top1"} 0.5`) ||
		!strings.Contains(got, `action="check"} 0.75`) || !strings.Contains(got, `action="call"} 0.5`) ||
		strings.Contains(got, `pokerlab_value_`) {
		t.Fatalf("incorrect exposition:\n%s", got)
	}
	if w.Header().Get("Content-Type") != "text/plain; version=0.0.4; charset=utf-8" {
		t.Fatal("wrong Prometheus protocol")
	}
}

func TestActionHistoryKeepsCommittedGenerationsAndNetworks(t *testing.T) {
	m := NewMonitor("run-ui", 19, nil)
	preflop := MonitorActionGroup{Format: "3max", Street: "preflop", Source: "expected", Decisions: 2,
		Actions: [len(monitorActions)]float64{0.5, 1, 0.5}, Opportunities: [len(monitorActions)]uint64{2, 1, 1}}
	river := MonitorActionGroup{Format: "hu", Street: "river", Source: "sampled", Decisions: 1,
		Actions: [len(monitorActions)]float64{0, 0, 1}}
	m.Add(Generation{Iteration: 10, Population: &PopulationReport{Monitoring: []ModelObservation{
		{Line: "line-00", Head: "advantage", Actions: []MonitorActionGroup{preflop}},
	}}})
	m.Add(Generation{Iteration: 11, Population: &PopulationReport{Monitoring: []ModelObservation{
		{Line: "line-00", Head: "advantage", Actions: []MonitorActionGroup{river}},
		{Line: "line-01", Head: "advantage"},
	}}})
	m.Stage(12, "train", "advantage", "steps", 12288, nil)
	w := monitorRecorder(m, "/api/v1/actions")
	var body struct {
		Generations []actionHistoryGeneration `json:"generations"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &body); err != nil || w.Code != http.StatusOK || len(body.Generations) != 2 {
		t.Fatalf("bad actions response: %s", w.Body)
	}
	a, b := body.Generations[0], body.Generations[1]
	if a.Iteration != 10 || b.Iteration != 11 || m.live().ActionsThrough != 11 ||
		len(a.Models) != 1 || len(b.Models) != 2 || a.Models[0].Groups[0] != preflop ||
		b.Models[0].Groups[0] != river || b.Models[1].Line != "line-01" || len(b.Models[1].Groups) != 0 {
		t.Fatalf("actions history flattened or commingled networks: %s", w.Body)
	}
}

func TestMonitorBestRespectsMaskAndTargetTies(t *testing.T) {
	best, gap := monitorBest(cfr.Distribution{.9, .3, .3, -1}, 0b1110)
	if best != 1 || gap != 0 {
		t.Fatalf("ignored the mask or target tie: %d %f", best, gap)
	}
}
