package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"log"
	"net/http"
	"os"
	"sort"
	"strings"
	"time"

	"github.com/coder/websocket"
	"pokerlab/internal/hawkstore"
	"pokerlab/internal/lab"
)

type server struct {
	store      *hawkstore.Store
	run        string
	iterations int
	instance   string
	static     fs.FS
}

func main() {
	var (
		dsn        = flag.String("dsn", os.Getenv("POKERLAB_POSTGRES_DSN"), "Postgres DSN")
		run        = flag.String("run", "vr-hawk-v24", "Hawk run id")
		iterations = flag.Int("iterations", 10, "planned iterations")
		httpAddr   = flag.String("http", "127.0.0.1:8788", "loopback dashboard address")
		seed       = flag.Uint64("seed", 424242, "run seed")
	)
	flag.Parse()
	if *dsn == "" {
		fmt.Fprintln(os.Stderr, "POKERLAB_POSTGRES_DSN or --dsn is required")
		os.Exit(2)
	}
	ctx := context.Background()
	store, err := hawkstore.Open(ctx, *dsn)
	if err != nil {
		log.Fatal(err)
	}
	defer store.Close()
	if err := store.EnsureRun(ctx, *run, *iterations, *seed); err != nil {
		log.Fatal(err)
	}
	assets, err := fs.Sub(lab.DashboardAssets(), "dashboard_v2")
	if err != nil {
		log.Fatal(err)
	}
	s := &server{store: store, run: *run, iterations: *iterations, instance: fmt.Sprintf("%s-%d", *run, time.Now().UnixNano()), static: assets}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /{$}", s.index)
	ui := http.StripPrefix("/ui/", http.FileServer(http.FS(assets)))
	mux.HandleFunc("GET /ui/", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-store")
		ui.ServeHTTP(w, r)
	})
	mux.HandleFunc("GET /api/v1/live", s.live)
	mux.HandleFunc("GET /api/v1/stream", s.stream)
	mux.HandleFunc("GET /api/v1/models", s.models)
	mux.HandleFunc("GET /api/v1/fits", s.fits)
	mux.HandleFunc("GET /api/v1/actions", s.actions)
	mux.HandleFunc("GET /api/v1/traversal", s.traversal)
	mux.HandleFunc("GET /api/v1/generations", s.generations)
	mux.HandleFunc("GET /api/v1/generations/{iteration}", s.generation)
	mux.HandleFunc("GET /api/v1/decision-audits", func(w http.ResponseWriter, _ *http.Request) { writeJSON(w, []any{}) })
	mux.HandleFunc("POST /api/v1/ingest/status", s.ingestStatus)
	mux.HandleFunc("POST /api/v1/ingest/actions", s.ingestActions)
	mux.HandleFunc("POST /api/v1/ingest/targets", s.ingestTargets)
	mux.HandleFunc("POST /api/v1/ingest/metrics", s.ingestMetrics)
	mux.HandleFunc("POST /api/v1/ingest/model", s.ingestModel)
	mux.HandleFunc("POST /api/v1/ingest/arena", s.ingestArena)
	mux.HandleFunc("POST /api/v1/ingest/stage", s.ingestStage)
	log.Printf("hawk-api %s: http://%s", *run, *httpAddr)
	srv := &http.Server{Addr: *httpAddr, Handler: mux, ReadHeaderTimeout: 3 * time.Second, IdleTimeout: 30 * time.Second}
	log.Fatal(srv.ListenAndServe())
}

func (s *server) index(w http.ResponseWriter, r *http.Request) {
	data, err := fs.ReadFile(s.static, "index.html")
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	_, _ = w.Write(data)
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	_ = json.NewEncoder(w).Encode(v)
}

func (s *server) live(w http.ResponseWriter, _ *http.Request) {
	value, err := s.snapshot(context.Background())
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadGateway)
		return
	}
	writeJSON(w, value)
}

func (s *server) snapshot(ctx context.Context) (map[string]any, error) {
	iterations, err := s.store.Iterations(ctx, s.run)
	if err != nil {
		return nil, err
	}
	metrics, err := s.store.MetricRows(ctx, s.run)
	if err != nil {
		return nil, err
	}
	actions, err := s.store.ActionRows(ctx, s.run)
	if err != nil {
		return nil, err
	}
	targets, err := s.store.TargetRows(ctx, s.run)
	if err != nil {
		return nil, err
	}
	current := hawkstore.Iteration{Iteration: 0, Stage: "idle", Detail: "Waiting for collector"}
	if len(iterations) > 0 {
		current = iterations[len(iterations)-1]
	}
	committed := 0
	for _, it := range iterations {
		if it.BundlePath != "" {
			committed = it.Iteration
		}
	}
	revision := 0
	for _, t := range targets {
		revision = max(revision, t.Iteration)
	}
	actionThrough := 0
	for _, a := range actions {
		actionThrough = max(actionThrough, a.Iteration)
	}
	cursor := int64(0)
	for _, m := range metrics {
		cursor = m.Seq
	}
	started := time.Now()
	if current.StartedAt != nil {
		started = *current.StartedAt
	}
	nps := 0.0
	if current.CollectSeconds > 0 {
		nps = float64(current.Nodes) / current.CollectSeconds
	}
	totalRoots := current.TotalRoots
	if totalRoots <= 0 {
		totalRoots = 5000
	}
	doneRoots := current.Roots
	if current.Stage == "complete" {
		doneRoots = totalRoots
	}
	return map[string]any{
		"storage": "postgres", "artifact_storage": "filesystem", "worker_transport": "loopback",
		"run": s.run, "arm": "policy", "source": "live",
		"stage": current.Stage, "detail": current.Detail, "device": "cuda",
		"traverser": "hawk-collect", "iteration": current.Iteration, "iterations": s.iterations,
		"started_at": started, "elapsed_seconds": current.CollectSeconds,
		"unit": "roots", "done": doneRoots, "total": totalRoots,
		"nodes": current.Nodes, "nodes_per_second": nps, "examples": current.Rows,
		"completed_tournaments": current.Roots,
		"inference":             map[string]any{"mean_batch_size": 0, "max_batch_size": 0, "queue_p95_ms_bucket": 0},
		"models":                []any{}, "losses": []any{},
		"committed": committed, "fit_cursor": cursor, "coverage_revision": revision,
		"actions_through": actionThrough, "decision_revision": 0, "instance": s.instance,
	}, nil
}

func (s *server) stream(w http.ResponseWriter, r *http.Request) {
	conn, err := websocket.Accept(w, r, nil)
	if err != nil {
		return
	}
	defer conn.Close(websocket.StatusNormalClosure, "")
	t := time.NewTicker(time.Second)
	defer t.Stop()
	for {
		value, err := s.snapshot(r.Context())
		if err == nil {
			data, _ := json.Marshal(value)
			if err := conn.Write(r.Context(), websocket.MessageText, data); err != nil {
				return
			}
		}
		select {
		case <-r.Context().Done():
			return
		case <-t.C:
		}
	}
}

func (s *server) models(w http.ResponseWriter, _ *http.Request) {
	metrics, err := s.store.MetricRows(context.Background(), s.run)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadGateway)
		return
	}
	final := map[string]hawkstore.MetricRow{}
	for _, m := range metrics {
		if m.Step < m.Steps {
			continue
		}
		key := fmt.Sprintf("%d/%s/%s", m.Iteration, m.Head, m.Line)
		if old, ok := final[key]; !ok || m.Step >= old.Step {
			final[key] = m
		}
	}
	out := make([]map[string]any, 0, len(final))
	for _, m := range final {
		accuracy := map[string]any{
			"metric": "holdout_top1", "eligible": m.Rows,
			"correct":     int64(m.Accuracy * float64(m.Rows)),
			"loss_metric": "holdout_ce", "validation_loss": m.ValidationLoss,
		}
		fitLabel := fmt.Sprintf("G%d", m.Iteration)
		if strings.HasPrefix(m.Line, "br-I") {
			fitLabel = fmt.Sprintf("G%d-%s", m.Iteration, strings.TrimPrefix(m.Line, "br-"))
		}
		out = append(out, map[string]any{
			"fit_label": fitLabel, "line": m.Line, "head": m.Head, "iteration": m.Iteration, "step": m.Step, "steps": m.Steps,
			"loss": m.Loss, "entropy": m.Entropy, "rows": m.Rows, "validation_iteration": m.Iteration,
			"accuracy": accuracy, "effective_batch_size": 2048,
			"peak_allocated_bytes": m.PeakAllocated,
		})
	}
	sort.Slice(out, func(i, j int) bool {
		a, b := out[i]["iteration"].(int), out[j]["iteration"].(int)
		if a != b {
			return a < b
		}
		return out[i]["head"].(string) < out[j]["head"].(string)
	})
	writeJSON(w, map[string]any{"models": out, "action_order": []string{"Fold", "Check", "Call", "Min-raise", "Half-pot", "Pot", "All-in"}})
}

func (s *server) fits(w http.ResponseWriter, r *http.Request) {
	metrics, err := s.store.MetricRows(context.Background(), s.run)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadGateway)
		return
	}
	head, line := r.URL.Query().Get("head"), r.URL.Query().Get("line")
	after := int64(0)
	if v := r.URL.Query().Get("after"); v != "" {
		fmt.Sscan(v, &after)
	}
	points := make([]map[string]any, 0)
	for _, m := range metrics {
		if m.Seq <= after || (head != "" && m.Head != head) || (line != "" && m.Line != line) {
			continue
		}
		points = append(points, map[string]any{
			"iteration": m.Iteration, "head": m.Head, "step": m.Step, "loss": m.Loss,
			"sequence": m.Seq, "line": m.Line, "network": m.Head,
		})
		if len(points) >= 256 {
			break
		}
	}
	cursor := after
	if len(points) > 0 {
		cursor = int64(points[len(points)-1]["sequence"].(int64))
	}
	writeJSON(w, map[string]any{"points": points, "cursor": cursor, "reset": false})
}

func (s *server) actions(w http.ResponseWriter, _ *http.Request) {
	rows, err := s.store.ActionRows(context.Background(), s.run)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadGateway)
		return
	}
	byIteration := map[int][]hawkstore.Action{}
	for _, a := range rows {
		byIteration[a.Iteration] = append(byIteration[a.Iteration], a)
	}
	generations := make([]map[string]any, 0, len(byIteration))
	for iteration, list := range byIteration {
		groups := make([]map[string]any, 0, len(list))
		for _, a := range list {
			// The dashboard's action tab defaults to "expected"; Hawk
			// currently records actual traversal counts, so expose the same
			// aggregate under that label. The traversal tab keeps the exact
			// prefix/tree source labels.
			groups = append(groups, map[string]any{
				"format": a.Format, "street": a.Street, "source": "expected", "decisions": a.Decisions,
				"actions": a.Actions, "opportunities": a.Opportunities,
			})
		}
		generations = append(generations, map[string]any{
			"iteration": iteration,
			"models":    []any{map[string]any{"line": "line-00", "head": "policy", "groups": groups}},
		})
	}
	sort.Slice(generations, func(i, j int) bool {
		return generations[i]["iteration"].(int) < generations[j]["iteration"].(int)
	})
	writeJSON(w, map[string]any{"generations": generations})
}

func (s *server) traversal(w http.ResponseWriter, _ *http.Request) {
	targets, err := s.store.TargetRows(context.Background(), s.run)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadGateway)
		return
	}
	actions, err := s.store.ActionRows(context.Background(), s.run)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadGateway)
		return
	}
	byIteration := map[int][]hawkstore.Target{}
	for _, t := range targets {
		byIteration[t.Iteration] = append(byIteration[t.Iteration], t)
	}
	actionByIteration := map[int][]hawkstore.Action{}
	for _, a := range actions {
		actionByIteration[a.Iteration] = append(actionByIteration[a.Iteration], a)
	}
	var out []map[string]any
	for iteration, list := range byIteration {
		var totalAttempts, totalDecisions int64
		var totalTrees, totalRows [4]int64
		hands := make([]map[string]any, 0, len(list))
		for _, t := range list {
			decisions := int64(0)
			for _, n := range t.StreetTrees {
				decisions += n
			}
			totalAttempts += t.Attempts
			totalDecisions += decisions
			for i := range totalTrees {
				totalTrees[i] += t.StreetTrees[i]
				totalRows[i] += t.StreetRows[i]
			}
			huTrees, huRows := int64(0), int64(0)
			threeTrees, threeRows := int64(0), int64(0)
			for _, n := range t.FormatTrees[0] {
				huTrees += n
			}
			for _, n := range t.FormatRows[0] {
				huRows += n
			}
			for _, n := range t.FormatTrees[1] {
				threeTrees += n
			}
			for _, n := range t.FormatRows[1] {
				threeRows += n
			}
			hands = append(hands, map[string]any{
				"hand": t.Hand, "attempts": t.Attempts, "decision_trees": decisions,
				"street_trees": t.StreetTrees, "street_rows": t.StreetRows,
				"decision_trees_hu_3max": [2]int64{huTrees, threeTrees},
				"street_coverage_hu_3max": []any{
					map[string]any{"street_trees": t.FormatTrees[0], "street_rows": t.FormatRows[0], "decisions": huTrees, "rows": huRows},
					map[string]any{"street_trees": t.FormatTrees[1], "street_rows": t.FormatRows[1], "decisions": threeTrees, "rows": threeRows},
				},
			})
		}
		groups := make([]map[string]any, 0)
		for _, a := range actionByIteration[iteration] {
			groups = append(groups, map[string]any{
				"format": a.Format, "street": a.Street, "source": a.Source, "decisions": a.Decisions,
				"actions": a.Actions, "opportunities": a.Opportunities,
			})
		}
		line := map[string]any{
			"line": "line-00", "attempts": totalAttempts, "reached": totalAttempts,
			"decision_trees": totalDecisions, "rows": totalDecisions, "nodes": totalDecisions,
			"settled_leaves": totalDecisions, "aborted": 0, "hands": hands,
			"traversal_actions": groups, "sampled_actions_complete": true,
		}
		out = append(out, map[string]any{
			"protocol": "hawk-v24", "run": s.run, "generation": iteration,
			"format_streets_available": true,
			"total": map[string]any{
				"attempts": totalAttempts, "decision_trees": totalDecisions, "rows": totalDecisions,
				"street_trees": totalTrees, "street_rows": totalRows,
			},
			"hands": hands, "lines": []any{line},
		})
	}
	sort.Slice(out, func(i, j int) bool { return out[i]["generation"].(int) < out[j]["generation"].(int) })
	writeJSON(w, map[string]any{"generations": out})
}

func (s *server) generations(w http.ResponseWriter, _ *http.Request) {
	iterations, err := s.store.Iterations(context.Background(), s.run)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadGateway)
		return
	}
	out := make([]map[string]any, 0, len(iterations))
	for _, it := range iterations {
		out = append(out, map[string]any{
			"iteration": it.Iteration, "lines": 1, "settled_leaves": it.Rows,
			"regret_rows": it.Rows, "regret_seconds": it.CollectSeconds, "arena_results": 0,
		})
	}
	sort.Slice(out, func(i, j int) bool { return out[i]["iteration"].(int) > out[j]["iteration"].(int) })
	writeJSON(w, map[string]any{"generations": out})
}

func (s *server) generation(w http.ResponseWriter, r *http.Request) {
	var want int
	fmt.Sscan(r.PathValue("iteration"), &want)
	iterations, err := s.store.Iterations(context.Background(), s.run)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadGateway)
		return
	}
	for _, it := range iterations {
		if it.Iteration == want {
			arenas, _ := s.store.ArenaRows(context.Background(), s.run)
			results := make([]map[string]any, 0)
			for _, a := range arenas {
				if a.Iteration != want {
					continue
				}
				lineup := a.Lineup
				if lineup == "" {
					lineup = a.Label
				}
				results = append(results, map[string]any{
					"label": a.Label, "lineup": lineup, "players": a.Players,
					"seed_blocks": a.Tournaments, "win_pct": a.WinRate * 100,
					"delta_pct_points": 0.0, "bb_per_hand": a.BBPerHand, "roi": a.ROI,
					"hu_win_pct": a.HUWinRate * 100, "hu_tournaments": a.HUTournaments,
					"three_max_wins": a.ThreeMaxWins, "hands": a.Hands,
				})
			}
			payload := map[string]any{
				"iteration": it.Iteration, "stage": it.Stage, "detail": it.Detail,
				"hands": it.Hands, "roots": it.Roots, "nodes": it.Nodes, "rows": it.Rows,
				"capped": it.Capped, "aborted": it.Aborted, "br": it.BR, "hof": it.Hof,
				"fixed_draws": it.Fixed, "collect_seconds": it.CollectSeconds,
				"bundle_path": it.BundlePath, "model_sha256": it.ModelSHA, "parameters": it.Parameters,
				"results": results,
			}
			writeJSON(w, payload)
			return
		}
	}
	http.NotFound(w, r)
}

func decodeBody(r *http.Request, v any) error {
	defer r.Body.Close()
	data, err := io.ReadAll(io.LimitReader(r.Body, 8<<20))
	if err != nil {
		return err
	}
	return json.Unmarshal(data, v)
}

func (s *server) ingestStatus(w http.ResponseWriter, r *http.Request) {
	var c hawkstore.Collect
	if err := decodeBody(r, &c); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	if c.Run == "" {
		c.Run = s.run
	}
	if err := s.store.Collect(r.Context(), c); err != nil {
		http.Error(w, err.Error(), http.StatusBadGateway)
		return
	}
	writeJSON(w, map[string]any{"ok": true})
}

func (s *server) ingestActions(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Run       string             `json:"run"`
		Iteration int                `json:"iteration"`
		Actions   []hawkstore.Action `json:"actions"`
	}
	if err := decodeBody(r, &body); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	if body.Run == "" {
		body.Run = s.run
	}
	if err := s.store.Actions(r.Context(), body.Run, body.Iteration, body.Actions); err != nil {
		http.Error(w, err.Error(), http.StatusBadGateway)
		return
	}
	writeJSON(w, map[string]any{"ok": true})
}

func (s *server) ingestTargets(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Run       string             `json:"run"`
		Iteration int                `json:"iteration"`
		Targets   []hawkstore.Target `json:"targets"`
	}
	if err := decodeBody(r, &body); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	if body.Run == "" {
		body.Run = s.run
	}
	if err := s.store.Targets(r.Context(), body.Run, body.Iteration, body.Targets); err != nil {
		http.Error(w, err.Error(), http.StatusBadGateway)
		return
	}
	writeJSON(w, map[string]any{"ok": true})
}

func (s *server) ingestMetrics(w http.ResponseWriter, r *http.Request) {
	var m hawkstore.Metric
	if err := decodeBody(r, &m); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	if m.Run == "" {
		m.Run = s.run
	}
	if err := s.store.Metric(r.Context(), m); err != nil {
		http.Error(w, err.Error(), http.StatusBadGateway)
		return
	}
	writeJSON(w, map[string]any{"ok": true})
}

func (s *server) ingestArena(w http.ResponseWriter, r *http.Request) {
	var a hawkstore.Arena
	if err := decodeBody(r, &a); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	if a.Run == "" {
		a.Run = s.run
	}
	if err := s.store.Arena(r.Context(), a); err != nil {
		http.Error(w, err.Error(), http.StatusBadGateway)
		return
	}
	writeJSON(w, map[string]any{"ok": true})
}

func (s *server) ingestModel(w http.ResponseWriter, r *http.Request) {
	var m hawkstore.Model
	if err := decodeBody(r, &m); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	if m.Run == "" {
		m.Run = s.run
	}
	if err := s.store.Model(r.Context(), m); err != nil {
		http.Error(w, err.Error(), http.StatusBadGateway)
		return
	}
	if m.Role == "policy" {
		if err := s.store.Bundle(r.Context(), m.Run, m.Iteration, m.Path, m.SHA256, m.Parameters); err != nil {
			http.Error(w, err.Error(), http.StatusBadGateway)
			return
		}
	}
	writeJSON(w, map[string]any{"ok": true})
}

func (s *server) ingestStage(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Run       string `json:"run"`
		Iteration int    `json:"iteration"`
		Stage     string `json:"stage"`
		Detail    string `json:"detail"`
		Done      int    `json:"done"`
		Total     int    `json:"total"`
	}
	if err := decodeBody(r, &body); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	if body.Run == "" {
		body.Run = s.run
	}
	if err := s.store.Stage(r.Context(), body.Run, body.Iteration, body.Stage, body.Detail, body.Done, body.Total); err != nil {
		http.Error(w, err.Error(), http.StatusBadGateway)
		return
	}
	writeJSON(w, map[string]any{"ok": true})
}
