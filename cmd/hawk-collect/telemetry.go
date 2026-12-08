package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"sync"
	"time"

	"pokerlab/internal/cfr"
	"pokerlab/internal/hawkstore"
)

type actionKey struct {
	format, street, source string
}

type actionCounter struct {
	decisions int64
	actions   [7]int64
}

type telemetry struct {
	mu            sync.Mutex
	attempts      [25]int64
	targets       [25][4]int64
	targetFormats [25][2][4]int64
	actions       map[actionKey]*actionCounter
}

func newTelemetry() *telemetry {
	return &telemetry{actions: make(map[actionKey]*actionCounter)}
}

var streetNames = [...]string{"preflop", "flop", "turn", "river"}
var sourceNames = [...]string{"prefix-hero", "prefix-opponents", "tree-opponents"}

func (t *telemetry) record(target int, actions *cfr.TraversalActions) {
	if actions == nil || target < 1 || target >= len(t.targets) {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	sources := [...]*cfr.ActionHistogram{&actions.PrefixHero, &actions.PrefixOpponents, &actions.TreeOpponents}
	for players := 0; players < 2; players++ {
		format := "hu"
		if players == 1 {
			format = "3max"
		}
		for street := 0; street < 4; street++ {
			for source, h := range sources {
				key := actionKey{format: format, street: streetNames[street], source: sourceNames[source]}
				c := t.actions[key]
				if c == nil {
					c = &actionCounter{}
					t.actions[key] = c
				}
				for slot := 0; slot < 7; slot++ {
					n := int64(h[players][street][slot])
					c.actions[slot] += n
					c.decisions += n
					t.targets[target][street] += n
					t.targetFormats[target][players][street] += n
				}
			}
		}
	}
}

func (t *telemetry) snapshot(run string, iteration int) ([]hawkstore.Target, []hawkstore.Action) {
	t.mu.Lock()
	defer t.mu.Unlock()
	targets := make([]hawkstore.Target, 0, 23)
	for hand := 1; hand < len(t.targets); hand++ {
		var trees, rows, huTrees, huRows, threeTrees, threeRows [4]int64
		for street := 0; street < 4; street++ {
			trees[street] = t.targets[hand][street]
			rows[street] = t.targets[hand][street]
			huTrees[street] = t.targetFormats[hand][0][street]
			huRows[street] = t.targetFormats[hand][0][street]
			threeTrees[street] = t.targetFormats[hand][1][street]
			threeRows[street] = t.targetFormats[hand][1][street]
		}
		targets = append(targets, hawkstore.Target{Run: run, Iteration: iteration, Hand: hand, Attempts: t.attempts[hand],
			StreetTrees: trees, StreetRows: rows,
			FormatTrees: [2][4]int64{huTrees, threeTrees}, FormatRows: [2][4]int64{huRows, threeRows}})
	}
	actions := make([]hawkstore.Action, 0, len(t.actions))
	for key, c := range t.actions {
		var values [7]float64
		var opportunities [7]int64
		for i := range c.actions {
			values[i] = float64(c.actions[i])
			opportunities[i] = c.actions[i]
		}
		actions = append(actions, hawkstore.Action{Run: run, Iteration: iteration, Format: key.format, Street: key.street,
			Source: key.source, Decisions: c.decisions, Actions: values, Opportunities: opportunities})
	}
	return targets, actions
}

func (t *telemetry) attempt(hand int) {
	if hand < 1 || hand >= len(t.attempts) {
		return
	}
	t.mu.Lock()
	t.attempts[hand]++
	t.mu.Unlock()
}

type apiClient struct {
	url string
	run string
	mu  sync.Mutex
}

func newAPIClient(url, run string) *apiClient {
	if url == "" {
		return nil
	}
	return &apiClient{url: url, run: run}
}

func (c *apiClient) post(path string, value any) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	body, err := json.Marshal(value)
	if err != nil {
		return
	}
	req, err := http.NewRequest(http.MethodPost, c.url+path, bytes.NewReader(body))
	if err != nil {
		return
	}
	req.Header.Set("Content-Type", "application/json")
	client := &http.Client{Timeout: 2 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return
	}
	_ = resp.Body.Close()
}

func (c *apiClient) status(payload hawkstore.Collect) { c.post("/api/v1/ingest/status", payload) }

func (c *apiClient) targets(run string, iteration int, rows []hawkstore.Target) {
	c.post("/api/v1/ingest/targets", struct {
		Run       string             `json:"run"`
		Iteration int                `json:"iteration"`
		Targets   []hawkstore.Target `json:"targets"`
	}{run, iteration, rows})
}

func (c *apiClient) actions(run string, iteration int, rows []hawkstore.Action) {
	c.post("/api/v1/ingest/actions", struct {
		Run       string             `json:"run"`
		Iteration int                `json:"iteration"`
		Actions   []hawkstore.Action `json:"actions"`
	}{run, iteration, rows})
}
func (c *apiClient) stage(run string, iteration int, stage, detail string, done, total int) {
	c.post("/api/v1/ingest/stage", map[string]any{"run": run, "iteration": iteration, "stage": stage, "detail": detail, "done": done, "total": total})
}
