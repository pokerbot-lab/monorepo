package lab

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"time"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/objectstore"
	"pokerlab/internal/wire"
)

type ArchiveMonitorOptions struct {
	Manifest       string
	HTTP           string
	Follow         string
	SampleRoots    int
	Python         string
	Device         string
	DecisionAudits bool
}

func ServeArchiveMonitor(ctx context.Context, o ArchiveMonitorOptions) error {
	if o.HTTP == "" || o.SampleRoots < 0 || o.SampleRoots > 64 {
		return fmt.Errorf("archive monitor needs a loopback address and 0..64 probe roots")
	}
	archive, err := readMonitorManifest(o.Manifest)
	if err != nil {
		return err
	}
	if archive.Status.Run == "" {
		return fmt.Errorf("manifest does not describe a run")
	}
	if leaf := archive.Options.MatchedHandLeaf; leaf != "" && leaf != cfr.MatchedChip {
		return fmt.Errorf("archive uses a retired training recipe")
	}
	if o.DecisionAudits && (!archive.Options.DirectAdvantage || archive.Options.ArtifactBucket == "" ||
		o.Python == "" || os.Getenv("POKERLAB_POSTGRES_DSN") == "") {
		return fmt.Errorf("--decision-audits requires a durable direct Advantage run, PostgreSQL and CPU worker Python")
	}
	if o.SampleRoots > 0 {
		h := archive.Status.History
		if len(h) == 0 {
			return fmt.Errorf("frozen probes require a committed generation")
		}
		g, err := probeArchivedCohort(ctx, archive.Status.Run, h[len(h)-1].Iteration, o)
		if err != nil {
			return err
		}
		h[len(h)-1] = g
	}
	m := archiveMonitor(archive)
	m.coverage = newCoverageBook(filepath.Dir(o.Manifest), archive.Status.Run, archive.Options.ChipParent)
	if archive.Options.DirectAdvantage {
		m.decisions = &decisionBook{dir: filepath.Dir(o.Manifest), run: archive.Status.Run, parent: archive.Options.ChipParent}
	}
	handler := m.HTTP()
	if o.Follow != "" {
		if o.SampleRoots != 0 {
			return fmt.Errorf("--follow does not run frozen model probes")
		}
		handler, err = followMonitor(ctx, o, archive, m)
		if err != nil {
			return err
		}
	}
	listener, err := listenLocal(o.HTTP)
	if err != nil {
		return err
	}
	log.Printf("monitor %s: http://%s (no training)", archive.Status.Run, listener.Addr())
	if o.Follow == "" && archive.Options.MatchedHandLeaf == cfr.MatchedChip &&
		archive.Options.ArtifactBucket != "" && os.Getenv("POKERLAB_POSTGRES_DSN") != "" {
		go m.coverage.backfillArchive(ctx, archive.Options, m.live().Committed)
	}
	if o.DecisionAudits {
		go m.decisions.collect(ctx, o.Manifest, o.Python, archive.Rules)
	}
	server := &http.Server{Handler: handler, ReadHeaderTimeout: 3 * time.Second, IdleTimeout: 30 * time.Second}
	go func() {
		<-ctx.Done()
		_ = server.Close()
	}()
	err = server.Serve(listener)
	if errors.Is(err, http.ErrServerClosed) {
		return nil
	}
	return err
}

func (b *coverageBook) backfillArchive(ctx context.Context, o Options, committed int) {
	first := max(o.baseGeneration()+1, committed-terminalReplayWindow+1)
	if first > committed {
		return
	}
	osrc, err := objectstore.Open(ctx, b.run, o.ArtifactBucket, false)
	if err != nil {
		log.Printf("archive %s coverage: %v", b.run, err)
		return
	}
	for it := committed; it >= first && ctx.Err() == nil; it-- {
		if b.has(it) {
			continue
		}
		scan, cancel := context.WithTimeout(ctx, 90*time.Second)
		_, err := b.collect(scan, o, osrc, it)
		cancel()
		if err != nil && ctx.Err() == nil {
			log.Printf("archive %s G%d coverage: %v", b.run, it, err)
		}
	}
}

func readMonitorManifest(path string) (out manifest, err error) {
	f, err := os.Open(path)
	if err != nil {
		return out, err
	}
	defer f.Close()
	err = json.NewDecoder(io.LimitReader(f, 96<<20)).Decode(&out)
	return out, err
}

func archiveMonitor(archive manifest) *Monitor {
	s := archive.Status
	m := NewMonitor(s.Run, s.Iterations, nil)
	generations, losses := s.History, s.Losses
	s.History, s.Losses, s.Probes = nil, nil, nil
	s.Source = "archive"
	m.view = s
	m.view.DirectAdvantage = archive.Options.DirectAdvantage
	m.setArm(archive.Options.MatchedHandLeaf)
	m.setChipParent(archive.Options.ChipParent)
	if m.view.Arm == "" {
		m.view.Arm = "legacy"
	}
	if s.StartedAt.IsZero() {
		m.view.StartedAt = time.Now()
	}
	m.stopped = m.view.StartedAt.Add(time.Duration(s.Elapsed * float64(time.Second)))
	for _, g := range generations {
		if p := g.Population; p != nil {
			copyReport := *p
			copyReport.Candidates = slices.Clone(p.Candidates)
			for i, c := range p.Candidates {
				if c != nil && c.Member != nil && slices.ContainsFunc(c.Member.Stages, archivedStage) {
					candidate, member := *c, *c.Member
					member.Stages = slices.DeleteFunc(slices.Clone(member.Stages), archivedStage)
					candidate.Member = &member
					copyReport.Candidates[i] = &candidate
				}
			}
			g.Population = &copyReport
		}
		m.Add(g)
	}
	for _, loss := range losses {
		if !validLoss(loss.Loss) {
			continue
		}
		if loss.Network == "" {
			for _, h := range []string{"advantage", "policy"} {
				if len(loss.Head) >= len(h) && loss.Head[len(loss.Head)-len(h):] == h {
					loss.Network = h
					break
				}
			}
		}
		if loss.Network != "advantage" && loss.Network != "policy" {
			continue
		}
		m.lossSeq++
		loss.Sequence, loss.Line = m.lossSeq, fitLine(loss.Head)
		m.view.Losses = append(m.view.Losses, loss)
	}
	return m
}

func archivedStage(s DatasetStage) bool {
	return s.Kind != "regret" && s.Kind != "strategy"
}

func probeArchivedCohort(ctx context.Context, id string, it int, o ArchiveMonitorOptions) (Generation, error) {
	setup, err := loadFixedPrefix(ctx, id, it)
	if err != nil {
		return Generation{}, err
	}
	if setup.options.MatchedHandLeaf == "" || setup.committed != it {
		return Generation{}, fmt.Errorf("frozen monitor probes require the latest committed matched cohort")
	}
	h := setup.history
	g := h[len(h)-1]
	p := *g.Population
	p.Monitoring = nil
	p.Candidates = make([]*PopulationCandidate, len(g.Population.Candidates))
	for i, c := range g.Population.Candidates {
		candidate, member := *c, *c.Member
		candidate.Member = &member
		p.Candidates[i] = &candidate
	}
	g.Population = &p
	var models []*wire.Model
	appendModels := func(m *PopulationMember) {
		models = append(models, m.Advantage.GetModel())
		if m.Policy != nil {
			models = append(models, m.Policy.GetModel())
		}
	}
	for _, previous := range h[max(0, len(h)-3):] {
		for _, c := range previous.Population.Candidates {
			appendModels(c.Member)
		}
	}
	parents := setup.options.cohortStart(setup.objects)
	if len(h) > 1 {
		for i, c := range h[len(h)-2].Population.Candidates {
			parents[i] = c.Member
		}
	} else if setup.options.ChipParent != nil {
		for _, m := range parents {
			appendModels(m)
		}
	}
	err = cfr.Parallel(ctx, len(models), 4, func(ctx context.Context, i int) error {
		return setup.objects.RegisterCheckpoint(ctx, models[i].Path, models[i].Id)
	})
	if err != nil {
		return Generation{}, err
	}
	hub := neural.NewHub()
	hub.SetCheckpointSource(setup.objects.Download)
	device, stop, err := startAuditWorker(ctx, hub, o.Python, o.Device, 12)
	if err != nil {
		return Generation{}, err
	}
	defer stop()
	log.Printf("archive probe G%d: %s, no optimizer or fits", it, device)
	b := neural.NewBatcher(ctx, auditBatchConfig(), hub.Infer)
	defer b.Close()
	opt := setup.options
	opt.MonitorSampleRoots = o.SampleRoots
	r := run{options: opt, rules: setup.rules, history: h[:len(h)-1], batcher: b, monitor: NewMonitor(id, it, b)}
	r.collectModelObservations(ctx, it, &p, parents, populationPolicies(parents))
	return g, nil
}
