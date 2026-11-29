package lab

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"pokerlab/internal/cfr"
	"pokerlab/internal/objectstore"
)

type monitorFollower struct {
	address, manifestPath string
	book                  *coverageBook
	client                http.Client
	mu                    sync.Mutex
	saved                 *Monitor
	modified              time.Time
}

func followMonitor(ctx context.Context, o ArchiveMonitorOptions, saved manifest, m *Monitor) (http.Handler, error) {
	host, port, err := net.SplitHostPort(o.Follow)
	n, portErr := strconv.Atoi(port)
	if err != nil || portErr != nil || n < 1 || n > 65535 || !net.ParseIP(host).IsLoopback() || o.Follow == o.HTTP {
		return nil, fmt.Errorf("--follow needs a different numeric loopback host:port")
	}
	if !supervisedRunID.MatchString(saved.Status.Run) || saved.Options.MatchedHandLeaf != cfr.MatchedChip ||
		saved.Options.ArtifactBucket == "" || os.Getenv("POKERLAB_POSTGRES_DSN") == "" {
		return nil, fmt.Errorf("--follow needs a durable Chip EV manifest and read access to PostgreSQL and MinIO")
	}
	osrc, err := objectstore.Open(ctx, saved.Status.Run, saved.Options.ArtifactBucket, false)
	if err != nil {
		return nil, err
	}
	f := &monitorFollower{address: "http://" + o.Follow, manifestPath: o.Manifest, book: m.coverage, saved: m,
		client: http.Client{Timeout: 3 * time.Second, Transport: &http.Transport{},
			CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}}
	if _, err := f.live(ctx); err != nil {
		return nil, fmt.Errorf("cannot follow %s: %w", saved.Status.Run, err)
	}
	go f.collect(ctx, saved.Options, osrc)
	page := m.HTTP()
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		path := r.URL.Path
		if r.Method == http.MethodGet {
			switch {
			case path == "/api/v1/live":
				sendMonitorJSON(w, f.snapshot(r.Context()))
				return
			case path == "/api/v1/stream":
				serveMonitorWS(w, r, func() any { return f.snapshot(r.Context()) })
				return
			case path == "/api/v1/actions":
				// A running older API may not have this endpoint; its
				// committed manifest already contains the action samples.
				f.archive().actionHistory(w, r)
				return
			case path == "/api/v1/decision-audits":
				f.archive().decisionHistory(w, r)
				return
			case path == "/api/status", path == "/api/v1/models", path == "/api/v1/fits", path == "/api/v1/generations",
				strings.HasPrefix(path, "/api/v1/generations/"):
				if _, err := f.live(r.Context()); err == nil && f.forward(w, r) {
					return
				}
				f.archive().HTTP().ServeHTTP(w, r)
				return
			}
		}
		page.ServeHTTP(w, r)
	}), nil
}

func (f *monitorFollower) request(ctx context.Context, path string) (*http.Response, error) {
	r, err := http.NewRequestWithContext(ctx, http.MethodGet, f.address+path, nil)
	if err != nil {
		return nil, err
	}
	return f.client.Do(r)
}

func (f *monitorFollower) live(ctx context.Context) (out monitorLive, err error) {
	res, err := f.request(ctx, "/api/v1/live")
	if err != nil {
		return out, err
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		return out, fmt.Errorf("live API returned %s", res.Status)
	}
	if err := json.NewDecoder(io.LimitReader(res.Body, 1<<20)).Decode(&out); err != nil {
		return out, err
	}
	if out.Run != f.book.run || out.Source != "live" {
		return out, fmt.Errorf("live API belongs to a different run or archive")
	}
	out.CoverageRevision = f.book.revision()
	archive := f.archive().live()
	out.ActionsThrough, out.DecisionRevision = archive.ActionsThrough, archive.DecisionRevision
	return out, nil
}

func (f *monitorFollower) forward(w http.ResponseWriter, r *http.Request) bool {
	res, err := f.request(r.Context(), r.URL.RequestURI())
	if err != nil {
		return false
	}
	defer res.Body.Close()
	if res.StatusCode >= 500 || res.StatusCode >= 300 && res.StatusCode < 400 {
		return false
	}
	w.Header().Set("Content-Type", res.Header.Get("Content-Type"))
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(res.StatusCode)
	_, _ = io.Copy(w, res.Body)
	return true
}

func (f *monitorFollower) archive() *Monitor {
	f.mu.Lock()
	defer f.mu.Unlock()
	info, err := os.Stat(f.manifestPath)
	if err == nil && !info.ModTime().Equal(f.modified) {
		if saved, err := readMonitorManifest(f.manifestPath); err == nil && saved.Status.Run == f.book.run {
			next := archiveMonitor(saved)
			next.coverage = f.book
			next.decisions = f.saved.decisions
			f.saved, f.modified = next, info.ModTime()
		}
	}
	return f.saved
}

func (f *monitorFollower) snapshot(ctx context.Context) monitorLive {
	if s, err := f.live(ctx); err == nil {
		return s
	}
	return f.archive().live()
}

func followerCoverageRange(o Options, s monitorLive) (first, last int) {
	// The live API counts only commits in this run: until its first
	// commit a continuation reports zero, not its absolute parent number.
	committed := max(o.baseGeneration(), s.Committed)
	first = max(o.baseGeneration()+1, committed-terminalReplayWindow+1)
	last = committed
	if s.Source == "live" {
		last++ // Completed traversal precedes the fitness commit.
	}
	return first, min(o.Iterations, last)
}

func (f *monitorFollower) collect(ctx context.Context, o Options, osrc *objectstore.Store) {
	tick := time.NewTicker(10 * time.Second)
	defer tick.Stop()
	warned := make(map[int]bool)
	for ctx.Err() == nil {
		s := f.snapshot(ctx)
		// Older payloads may already be retired. Existing JSON keeps their
		// coverage. Always try the live generation before its fits finish.
		first, last := followerCoverageRange(o, s)
		for it := first; it <= last && ctx.Err() == nil; it++ {
			scan, cancel := context.WithTimeout(ctx, 90*time.Second)
			ready, err := f.book.collect(scan, o, osrc, it)
			cancel()
			if err != nil && !warned[it] {
				log.Printf("G%d coverage: %v", it, err)
				warned[it] = true
			} else if ready {
				delete(warned, it)
			}
		}
		select {
		case <-ctx.Done():
			return
		case <-tick.C:
		}
	}
}
