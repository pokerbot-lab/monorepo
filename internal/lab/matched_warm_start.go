package lab

import (
	"context"
	"fmt"
	"log"

	"pokerlab/internal/cfr"
	"pokerlab/internal/objectstore"
	"pokerlab/internal/poker"
	"pokerlab/internal/wire"
)

const matchedWarmProtocol = "matched-rollout-warm-start-v1"

type MatchedWarmStart struct {
	Run        string            `json:"run"`
	Generation int               `json:"generation"`
	Lines      []MatchedWarmLine `json:"lines,omitempty"`
}

type MatchedWarmLine struct {
	Lineage   string      `json:"lineage"`
	Advantage *wire.Model `json:"advantage"`
	Policy    *wire.Model `json:"policy"`
	Value     *wire.Model `json:"value"`
}

type matchedWarmSource struct {
	objects *objectstore.Store
	refs    map[string]bool
}

func (o Options) validateMatchedWarmRequest() error {
	w := o.MatchedWarmStart
	if w == nil {
		return nil
	}
	if o.MatchedHandLeaf != cfr.MatchedRollout || o.MatchedArena == nil ||
		!supervisedRunID.MatchString(w.Run) || w.Generation < 1 || w.Generation > 64 {
		return fmt.Errorf("matched warm start requires a committed Chip EV source and a rollout run with a pinned arena")
	}
	return nil
}

func (o Options) validatePinnedWarmStart() error {
	if err := o.validateMatchedWarmRequest(); err != nil {
		return err
	}
	w := o.MatchedWarmStart
	if w == nil {
		return nil
	}
	if len(w.Lines) != 5 {
		return fmt.Errorf("warm source did not pin five lineages")
	}
	refs := make(map[string]bool)
	for i, l := range w.Lines {
		if l.Lineage != fmt.Sprintf("line-%02d", i) {
			return fmt.Errorf("warm source changed lineage ordering")
		}
		for _, h := range []struct {
			name  string
			model *wire.Model
		}{{"advantage", l.Advantage}, {"policy", l.Policy}, {"value", l.Value}} {
			m := h.model
			if m.GetHead() != h.name || !curveDigest(m.GetId()) || m.GetPath() == "" || refs[m.GetPath()] ||
				m.GetExactBlindClock() != (h.name != "value") ||
				m.GetStableAdvantageInference() != (h.name == "advantage") ||
				(m.GetProfileId() != "") != (h.name == "value") {
				return fmt.Errorf("invalid warm source %s %s", l.Lineage, h.name)
			}
			refs[m.GetPath()] = true
		}
	}
	return nil
}

// Pin PostgreSQL's receipts, never a mutable local manifest. Only model
// references cross this boundary: replay, strategies and optimizer tasks do not.
func pinMatchedWarmStart(ctx context.Context, opt *Options, rules poker.Rules) error {
	w := opt.MatchedWarmStart
	if w == nil {
		return nil
	}
	source, err := loadFixedPrefix(ctx, w.Run, w.Generation)
	if err != nil {
		return err
	}
	s := source.options
	pw, pb := opt.policyShape()
	sw, sb := s.policyShape()
	vw, vb := opt.valueShape()
	svw, svb := s.valueShape()
	if source.committed != w.Generation || s.Iterations != w.Generation || s.MatchedHandLeaf != cfr.MatchedChip ||
		s.ArtifactBucket != opt.ArtifactBucket || !sameArenaRules(source.rules, rules) ||
		s.Width != opt.Width || s.Blocks != opt.Blocks || sw != pw || sb != pb || svw != vw || svb != vb ||
		s.Seed == opt.Seed || s.Seed == opt.MatchedArena.Seed || s.MatchedArena != nil && s.MatchedArena.Seed == opt.MatchedArena.Seed {
		return fmt.Errorf("warm start needs the latest compatible Chip EV generation and new training/arena seeds")
	}
	// Do not mutate the caller's options pointer (also used for CLI/resume).
	pinned := &MatchedWarmStart{Run: w.Run, Generation: w.Generation}
	for _, c := range source.history[len(source.history)-1].Population.Candidates {
		m := c.Member
		pinned.Lines = append(pinned.Lines, MatchedWarmLine{
			Lineage: m.Lineage, Advantage: m.Advantage.GetModel(), Policy: m.Policy.GetModel(), Value: memberValue(m),
		})
	}
	opt.MatchedWarmStart = pinned
	return opt.validatePinnedWarmStart()
}

func openMatchedWarm(ctx context.Context, o Options) (*matchedWarmSource, error) {
	w := o.MatchedWarmStart
	if w == nil {
		return nil, nil
	}
	if err := o.validatePinnedWarmStart(); err != nil {
		return nil, err
	}
	s, err := objectstore.Open(ctx, w.Run, o.ArtifactBucket, false)
	if err != nil {
		return nil, err
	}
	out := &matchedWarmSource{s, make(map[string]bool)}
	var models []*wire.Model
	for _, line := range w.Lines {
		for _, m := range []*wire.Model{line.Advantage, line.Policy, line.Value} {
			out.refs[m.Path] = true
			models = append(models, m)
		}
	}
	if err := cfr.Parallel(ctx, len(models), 4, func(ctx context.Context, i int) error {
		m := models[i]
		return s.RegisterCheckpoint(ctx, m.Path, m.Id)
	}); err != nil {
		return nil, fmt.Errorf("verify warm source %s G%d: %w", w.Run, w.Generation, err)
	}
	log.Printf("warm source %s G%d: verified %d checkpoints (weights only, no replay)", w.Run, w.Generation, len(models))
	return out, nil
}

func (r *run) downloadLineageParent(ctx context.Context, ref string) (*wire.ArtifactLink, error) {
	if r.warmStart != nil && r.warmStart.refs[ref] {
		return r.warmStart.objects.Download(ctx, ref)
	}
	return r.objects.Download(ctx, ref)
}

func (o Options) cohortFounders() []*PopulationMember {
	pool := fixedFounders(o.PopulationSize)
	if o.MatchedWarmStart != nil {
		for i, p := range pool {
			src := o.MatchedWarmStart.Lines[i]
			p.Origin = "warm-start"
			p.Advantage = &wire.Trained{Model: src.Advantage}
			p.Policy = &wire.Trained{Model: src.Policy}
			p.Value = &ValueReport{Checkpoint: &wire.Trained{Model: src.Value}, ProfileID: src.Value.GetProfileId()}
		}
	}
	return pool
}

func (o Options) hasCohortParent(it int) bool {
	return it > 1 || o.MatchedWarmStart != nil
}
