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
	"time"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/wire"
)

type ArchiveMonitorOptions struct {
	Manifest    string
	HTTP        string
	SampleRoots int
	Python      string
	Device      string
}

func ServeArchiveMonitor(ctx context.Context, o ArchiveMonitorOptions) error {
	if o.HTTP == "" || o.SampleRoots < 0 || o.SampleRoots > 64 {
		return fmt.Errorf("archive monitor needs a loopback address and 0..64 probe roots")
	}
	f, err := os.Open(o.Manifest)
	if err != nil {
		return err
	}
	var archive manifest
	d := json.NewDecoder(io.LimitReader(f, 96<<20))
	err = d.Decode(&archive)
	_ = f.Close()
	if err != nil {
		return err
	}
	if archive.Status.Run == "" {
		return fmt.Errorf("manifest does not describe a run")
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
	listener, err := listenLocal(o.HTTP)
	if err != nil {
		return err
	}
	log.Printf("archive monitor %s: http://%s (read-only)", archive.Status.Run, listener.Addr())
	server := &http.Server{Handler: m.HTTP(), ReadHeaderTimeout: 3 * time.Second, IdleTimeout: 30 * time.Second}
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

func archiveMonitor(archive manifest) *Monitor {
	s := archive.Status
	m := NewMonitor(s.Run, s.Iterations, nil)
	generations, losses := s.History, s.Losses
	s.History, s.Losses, s.Probes = nil, nil, nil
	s.Source = "archive"
	m.view = s
	m.setArm(archive.Options.MatchedHandLeaf)
	if m.view.Arm == "" {
		m.view.Arm = "legacy"
	}
	if s.StartedAt.IsZero() {
		m.view.StartedAt = time.Now()
	}
	m.stopped = m.view.StartedAt.Add(time.Duration(s.Elapsed * float64(time.Second)))
	for _, g := range generations {
		m.Add(g)
	}
	for _, loss := range losses {
		if !validLoss(loss.Loss) {
			continue
		}
		m.lossSeq++
		loss.Sequence, loss.Line = m.lossSeq, fitLine(loss.Head)
		if loss.Network == "" {
			for _, h := range []string{"advantage", "policy", "value"} {
				if len(loss.Head) >= len(h) && loss.Head[len(loss.Head)-len(h):] == h {
					loss.Network = h
					break
				}
			}
		}
		m.view.Losses = append(m.view.Losses, loss)
	}
	return m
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
		candidate, member, value := *c, *c.Member, *c.Member.Value
		member.Value, candidate.Member = &value, &member
		p.Candidates[i] = &candidate
	}
	g.Population = &p
	var models []*wire.Model
	for _, previous := range h[max(0, len(h)-3):] {
		for _, c := range previous.Population.Candidates {
			m := c.Member
			models = append(models, m.Policy.GetModel(), m.Advantage.GetModel(), memberValue(m))
		}
	}
	err = cfr.Parallel(ctx, len(models), 4, func(ctx context.Context, i int) error {
		return setup.objects.RegisterCheckpoint(ctx, models[i].Path, models[i].Id)
	})
	if err != nil {
		return Generation{}, err
	}
	hub := neural.NewHub()
	var warm *matchedWarmSource
	if it == 1 {
		warm, err = openMatchedWarm(ctx, setup.options)
		if err != nil {
			return Generation{}, err
		}
	}
	hub.SetCheckpointSource(func(ctx context.Context, ref string) (*wire.ArtifactLink, error) {
		if warm != nil && warm.refs[ref] {
			return warm.objects.Download(ctx, ref)
		}
		return setup.objects.Download(ctx, ref)
	})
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
	opt.ValueValidationRoots = max(16, o.SampleRoots)
	r := run{options: opt, rules: setup.rules, history: h[:len(h)-1], batcher: b, monitor: NewMonitor(id, it, b)}
	parents := opt.cohortFounders()
	if len(h) > 1 {
		for i, c := range h[len(h)-2].Population.Candidates {
			parents[i] = c.Member
		}
	}
	r.collectModelObservations(ctx, it, &p, parents, populationPolicies(parents))
	current := make([]*PopulationMember, len(p.Candidates))
	for i, c := range p.Candidates {
		current[i] = c.Member
	}
	roster := populationPolicies(current)
	for i, member := range current {
		model, err := cfr.BindBoundaryModel(b, memberValue(member), member.Value.ProfileID)
		if err != nil {
			return Generation{}, err
		}
		q, err := r.validateValueTables(ctx, it, func(n int) (uint64, cfr.Table) {
			root, _ := populationRoot(opt.Seed, 9815, it, i, n, member.Policy.GetModel(), roster)
			return root.seed, r.monitorTable(root.table)
		}, model)
		if err != nil {
			log.Printf("archive G%d %s Value: %v", it, member.Lineage, err)
		} else {
			member.Value.Validation = q
		}
	}
	return g, nil
}
