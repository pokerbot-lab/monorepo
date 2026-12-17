package lab

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"sync/atomic"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"
)

type decisionBook struct {
	dir, run string
	parent   *ChipParent
	changes  atomic.Uint64
}

type decisionAuditRow struct {
	Generation int            `json:"generation"`
	Run        string         `json:"run"`
	Parent     bool           `json:"parent,omitempty"`
	Lines      []DecisionLine `json:"lines,omitempty"`
}

type decisionAuditTarget struct {
	decisionAuditRow
	shas map[string]string
}

type decisionAuditHistory struct {
	Protocol    string             `json:"protocol"`
	Blocks      int                `json:"blocks_per_case"`
	Fixtures    []DecisionCase     `json:"fixtures"`
	Generations []decisionAuditRow `json:"generations"`
}

func (b *decisionBook) revision() uint64 {
	if b == nil {
		return 0
	}
	return b.changes.Load()
}

func decisionTarget(run string, g Generation) (decisionAuditTarget, bool) {
	t := decisionAuditTarget{decisionAuditRow: decisionAuditRow{Generation: g.Iteration, Run: run}, shas: make(map[string]string)}
	if g.Population == nil || !g.Population.FixedCohort || len(g.Population.Candidates) != 5 {
		return t, false
	}
	for _, c := range g.Population.Candidates {
		if c == nil || c.Member == nil {
			return t, false
		}
		m := c.Member
		sha := m.Advantage.GetModel().GetId()
		if m.Lineage == "" || t.shas[m.Lineage] != "" || !curveDigest(sha) {
			return t, false
		}
		t.shas[m.Lineage] = sha
	}
	return t, true
}

func (b *decisionBook) targets(history []Generation) []decisionAuditTarget {
	var out []decisionAuditTarget
	if p := b.parent; p != nil && supervisedRunID.MatchString(p.Run) && len(p.Lines) == 5 {
		t := decisionAuditTarget{decisionAuditRow: decisionAuditRow{Generation: p.Generation, Run: p.Run, Parent: true},
			shas: make(map[string]string)}
		for i, l := range p.Lines {
			t.shas[fmt.Sprintf("line-%02d", i)] = l.Advantage.Digest
		}
		out = append(out, t)
	}
	for _, g := range history {
		if t, ok := decisionTarget(b.run, g); ok {
			out = append(out, t)
		}
	}
	return out
}

func (b *decisionBook) path(t decisionAuditTarget) string {
	dir := b.dir
	if t.Parent {
		dir = filepath.Join(filepath.Dir(dir), t.Run)
	}
	return filepath.Join(dir, fmt.Sprintf("decision-audit-g%04d.json", t.Generation))
}

func decisionSuiteHash(r DecisionAuditReport) ([32]byte, bool) {
	var zero [32]byte
	if r.Protocol != decisionAuditProtocol || r.Seed != DecisionAuditSeed || r.Blocks != DecisionAuditBlocks ||
		len(r.Fixtures) != 14 || !(r.Gap95PP > 0) {
		return zero, false
	}
	seen := make(map[string]bool)
	for _, f := range r.Fixtures {
		if f.ID == "" || seen[f.ID] || f.Players != 2 && f.Players != 3 ||
			f.Best != f.Expected || f.Best < 0 || f.Best >= poker.ActionCount {
			return zero, false
		}
		seen[f.ID] = true
		mask, ok := decisionAuditMask(f)
		if !ok || mask&(1<<f.Best) == 0 {
			return zero, false
		}
	}
	data, err := json.Marshal(r.Fixtures)
	if err != nil {
		return zero, false
	}
	return sha256.Sum256(data), true
}

func decisionAuditMask(f DecisionCase) (mask uint16, ok bool) {
	for _, a := range f.Actions {
		if a.Slot < 0 || a.Slot >= poker.ActionCount || mask&(1<<a.Slot) != 0 ||
			!(a.GapPP >= 0 && a.GapPP <= 100) || a.Slot == f.Best && a.GapPP != 0 {
			return 0, false
		}
		mask |= 1 << a.Slot
	}
	return mask, true
}

func (b *decisionBook) read(t decisionAuditTarget) (DecisionAuditReport, error) {
	var r DecisionAuditReport
	f, err := os.Open(b.path(t))
	if err != nil {
		return r, err
	}
	defer f.Close()
	err = json.NewDecoder(io.LimitReader(f, 2<<20)).Decode(&r)
	return r, err
}

func auditedDecisionLines(r DecisionAuditReport, target decisionAuditTarget) ([]DecisionLine, bool) {
	for _, c := range r.Cohorts {
		if c.Run != target.Run || c.Generation != target.Generation || !c.DirectAdvantage || len(c.Lines) != len(target.shas) {
			continue
		}
		var lines []DecisionLine
		seen := make(map[string]bool)
		for _, l := range c.Lines {
			if seen[l.Lineage] || target.shas[l.Lineage] != l.Advantage || !curveDigest(l.Advantage) ||
				len(l.Decisions) != len(r.Fixtures) {
				return nil, false
			}
			seen[l.Lineage] = true
			d := make([]DecisionPrediction, len(l.Decisions))
			for i, p := range l.Decisions {
				f := r.Fixtures[i]
				mask, ok := decisionAuditMask(f)
				if !ok || p.Fixture != f.ID || checkAuditProbabilities(p.Advantage[:], mask) != nil {
					return nil, false
				}
				d[i] = decisionPrediction(f, p.Advantage, p.Advantage)
			}
			l.Decisions = d
			lines = append(lines, l)
		}
		return lines, true
	}
	return nil, false
}

func (b *decisionBook) history(gens []Generation) decisionAuditHistory {
	out := decisionAuditHistory{Protocol: decisionAuditProtocol, Blocks: DecisionAuditBlocks,
		Generations: []decisionAuditRow{}, Fixtures: []DecisionCase{}}
	if b == nil {
		return out
	}
	targets := b.targets(gens)
	var suite [32]byte
	out.Generations = make([]decisionAuditRow, len(targets))
	// The newest valid receipt defines the reference; never compare
	// different fixture tables even if version names happen to agree.
	for i := len(targets) - 1; i >= 0; i-- {
		t := targets[i]
		out.Generations[i] = t.decisionAuditRow
		raw, err := b.read(t)
		if err != nil {
			continue
		}
		sum, ok := decisionSuiteHash(raw)
		if !ok || len(out.Fixtures) > 0 && suite != sum {
			continue
		}
		if lines, ok := auditedDecisionLines(raw, t); ok {
			suite, out.Fixtures, out.Generations[i].Lines = sum, raw.Fixtures, lines
		}
	}
	return out
}

func (m *Monitor) decisionHistory(w http.ResponseWriter, _ *http.Request) {
	m.mu.Lock()
	gens := slices.Clone(m.view.History)
	m.mu.Unlock()
	sendMonitorJSON(w, m.decisions.history(gens))
}

// collect runs an observational audit on CPU, after each commit. Completed
// reports survive checkpoint expiry and do not feed anything back into fit.
func (b *decisionBook) collect(ctx context.Context, manifestPath, python string, rules poker.Rules) {
	fixtures, err := decisionFixtures(rules)
	if err != nil {
		log.Printf("decision audit %s: %v", b.run, err)
		return
	}
	tick := time.NewTicker(10 * time.Second)
	defer tick.Stop()
	ref := DecisionAuditReport{Protocol: decisionAuditProtocol, Seed: DecisionAuditSeed, Blocks: DecisionAuditBlocks}
	failures := make(map[int]time.Time)
	var parentModified time.Time
	for ctx.Err() == nil {
		if saved, err := readMonitorManifest(manifestPath); err == nil && saved.Status.Run == b.run {
			h := saved.Status.History
			if targets := b.targets(nil); len(targets) == 1 {
				var modified time.Time
				if info, err := os.Stat(b.path(targets[0])); err == nil {
					modified = info.ModTime()
				}
				if modified != parentModified {
					parentModified = modified
					b.changes.Add(1)
				}
			}
			// Older checkpoints may have been retired; their saved audits
			// remain visible. Prefer the newest versions if catching up.
			for i := len(h) - 1; i >= max(0, len(h)-3) && ctx.Err() == nil; i-- {
				t, ok := decisionTarget(b.run, h[i])
				if !ok || time.Since(failures[t.Generation]) < time.Minute {
					continue
				}
				if raw, err := b.read(t); err == nil {
					if _, ok := decisionSuiteHash(raw); ok {
						if _, ok := auditedDecisionLines(raw, t); ok {
							continue
						}
					}
				}
				if err := b.audit(ctx, t, python, &ref, fixtures); err != nil && ctx.Err() == nil {
					failures[t.Generation] = time.Now()
					log.Printf("decision audit %s G%d: %v", b.run, t.Generation, err)
				}
			}
		}
		select {
		case <-ctx.Done():
			return
		case <-tick.C:
		}
	}
}

func (b *decisionBook) audit(ctx context.Context, t decisionAuditTarget, python string, ref *DecisionAuditReport, fixtures []decisionFixture) error {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Minute)
	defer cancel()
	setup, err := loadFixedPrefix(ctx, b.run, t.Generation)
	if err != nil {
		return err
	}
	c, device, err := auditDecisionCohort(ctx, b.run, setup, python, fixtures)
	if err != nil {
		return err
	}
	if len(ref.Fixtures) == 0 {
		if err := fillDecisionReference(ctx, ref, fixtures); err != nil {
			return err
		}
	}
	gradeDecisionCohort(&c, ref.Fixtures)
	r := *ref
	r.Device, r.Cohorts = device, []DecisionCohort{c}
	if _, ok := auditedDecisionLines(r, t); !ok {
		return fmt.Errorf("audit does not match the committed SHA pins")
	}
	if err := writeJSON(b.path(t), r); err != nil {
		return err
	}
	b.changes.Add(1)
	log.Printf("decision audit %s G%d: %d fixed positions × %d lines saved", b.run, t.Generation, len(ref.Fixtures), len(c.Lines))
	return nil
}
