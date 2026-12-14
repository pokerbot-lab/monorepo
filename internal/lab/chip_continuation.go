package lab

import (
	"context"
	"fmt"
	"log"
	"strings"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
	"pokerlab/internal/ledger"
	"pokerlab/internal/objectstore"
	"pokerlab/internal/wire"
)

const chipContinuationProtocol = "chip-ev-continuation-v1"

// ChipParent pins exactly the last committed generation's own weights and
// fresh regret shards. These immutable objects are copied to the child run;
// neither historical training tasks nor optimizer state are imported.
type ChipParent struct {
	Run               string           `json:"run"`
	Generation        int              `json:"generation"`
	CommittedBoundary bool             `json:"committed_boundary,omitempty"`
	Lines             []ChipParentLine `json:"lines,omitempty"`
}

type ChipParentLine struct {
	Advantage    ledger.Artifact   `json:"advantage"`
	Student      ledger.Artifact   `json:"student,omitzero"`
	Architecture string            `json:"architecture,omitempty"`
	Policy       ledger.Artifact   `json:"policy,omitzero"` // present only in a historical two-head continuation
	Regret       []ledger.Artifact `json:"regret"`
	Rows         uint64            `json:"regret_rows"`
}

func (o Options) baseGeneration() int {
	if o.ChipParent != nil {
		return o.ChipParent.Generation
	}
	return 0
}

func (o Options) validateChipParentRequest() error {
	p := o.ChipParent
	if p == nil {
		return nil
	}
	if !supervisedRunID.MatchString(p.Run) || p.Generation < 1 || p.Generation >= o.Iterations ||
		o.MatchedHandLeaf != cfr.MatchedChip || o.PopulationAveragePolicy {
		return fmt.Errorf("Chip EV continuation requires a source run, a committed generation and a later end generation")
	}
	return nil
}

func (o Options) validatePinnedChipParent(id string, artifacts map[string]ledger.Artifact) error {
	if err := o.validateChipParentRequest(); err != nil {
		return err
	}
	p := o.ChipParent
	if p == nil {
		return nil
	}
	if p.Run == id || len(p.Lines) != o.PopulationSize {
		return fmt.Errorf("missing or mis-scoped Chip EV parents")
	}
	check := func(a ledger.Artifact, key, ext string) bool {
		return fixedTaskArtifact(a.Name, key, ext) && curveDigest(a.Digest) && a.Bytes > 0 && artifacts[a.Name] == a
	}
	advantages, policies := make(map[string]bool), make(map[string]bool)
	for i, l := range p.Lines {
		member := memberID(p.Generation, fmt.Sprintf("learner-%02d", i))
		if !check(l.Advantage, fmt.Sprintf("%s-advantage-%04d", member, p.Generation), ".pt") ||
			advantages[l.Advantage.Digest] || len(l.Regret) == 0 || l.Rows == 0 {
			return fmt.Errorf("invalid parent Advantage or replay for Chip EV line-%02d", i)
		}
		advantages[l.Advantage.Digest] = true
		if l.Student.Name != "" {
			if !o.StructuredAdvantage || l.Architecture != "" || l.Student.Name != structuredParentName(p.Generation, i) ||
				!curveDigest(l.Student.Digest) || l.Student.Bytes <= 0 || l.Student == l.Advantage ||
				advantages[l.Student.Digest] || artifacts[l.Student.Name] != l.Student {
				return fmt.Errorf("invalid structured student for Chip EV line-%02d", i)
			}
			advantages[l.Student.Digest] = true
		} else if l.Architecture != o.advantageArchitecture() {
			return fmt.Errorf("unconverted parent for Chip EV line-%02d", i)
		}
		if o.DirectAdvantage {
			if l.Policy != (ledger.Artifact{}) {
				return fmt.Errorf("unexpected parent Policy for Chip EV line-%02d", i)
			}
		} else if !check(l.Policy, fmt.Sprintf("%s-policy-%04d", member, p.Generation), ".pt") || policies[l.Policy.Digest] {
			return fmt.Errorf("invalid historical parent Policy for Chip EV line-%02d", i)
		}
		policies[l.Policy.Digest] = true
		for part, a := range l.Regret {
			if !check(a, fmt.Sprintf("%s-regret-%04d-%05d", member, p.Generation, part), ".parquet") {
				return fmt.Errorf("invalid parent regret shard for Chip EV line-%02d", i)
			}
		}
	}
	return nil
}

func (p *ChipParent) students() []ledger.Artifact {
	var out []ledger.Artifact
	for _, l := range p.Lines {
		if l.Student.Name != "" {
			out = append(out, l.Student)
		}
	}
	return out
}

func (p *ChipParent) artifacts() []ledger.Artifact {
	var out []ledger.Artifact
	for _, l := range p.Lines {
		out = append(out, l.Advantage)
		if l.Policy.Name != "" {
			out = append(out, l.Policy)
		}
		out = append(out, l.Regret...)
	}
	return out
}

func pinChipParent(ctx context.Context, o *Options, rules poker.Rules) (*objectstore.Store, error) {
	if o.ChipParent == nil {
		return nil, nil
	}
	p := o.ChipParent
	if len(p.Lines) != 0 {
		return nil, fmt.Errorf("new Chip EV parents must be resolved from the ledger, not supplied by the caller")
	}
	source, err := loadFixedPrefix(ctx, p.Run, p.Generation)
	if err != nil {
		return nil, err
	}
	if err := compatibleChipParent(*o, rules, source); err != nil {
		return nil, err
	}
	pinned := &ChipParent{Run: p.Run, Generation: p.Generation, CommittedBoundary: p.CommittedBoundary}
	for _, c := range source.history[len(source.history)-1].Population.Candidates {
		m := c.Member
		fresh := m.Replay[len(m.Replay)-1]
		receipt := func(path string) ledger.Artifact { return source.artifacts[source.objects.Name(path)] }
		line := ChipParentLine{Advantage: receipt(m.Advantage.GetModel().GetPath()), Rows: fresh.Rows,
			Architecture: m.Advantage.GetModel().GetArchitecture()}
		if !o.DirectAdvantage {
			line.Policy = receipt(m.Policy.GetModel().GetPath())
		}
		for _, path := range fresh.Shards {
			line.Regret = append(line.Regret, receipt(path))
		}
		pinned.Lines = append(pinned.Lines, line)
	}
	o.ChipParent = pinned
	validation := *o
	// The verified source pins precede the worker transfer. The complete
	// child options are checked again once the students have been stored.
	if o.StructuredAdvantage && !source.options.StructuredAdvantage {
		validation.StructuredAdvantage = false
	}
	return source.objects, validation.validatePinnedChipParent("", source.artifacts)
}

func compatibleChipParent(o Options, rules poker.Rules, source runSetup) error {
	s := source.options
	if source.committed != o.baseGeneration() {
		return fmt.Errorf("requested parent G%d is not the latest committed generation (G%d)", o.baseGeneration(), source.committed)
	}
	final := source.state == "complete" && s.Iterations == source.committed
	if !final && (o.ChipParent == nil || !o.ChipParent.CommittedBoundary ||
		source.state != "running" && source.state != "failed") {
		return fmt.Errorf("continuation needs a completed Chip EV run or explicit --continue-chip-committed")
	}
	w, b := o.policyShape()
	sw, sb := s.policyShape()
	transfer := o.StructuredAdvantage && s.DirectAdvantage && !s.StructuredAdvantage &&
		s.Width == 256 && s.Blocks == 5 && o.Width == 256 && o.Blocks == 6 &&
		source.rules.StartingStack == 500
	if s.MatchedHandLeaf != cfr.MatchedChip || s.PopulationSize != o.PopulationSize ||
		s.ArtifactBucket != o.ArtifactBucket || !sameArenaRules(source.rules, rules) ||
		s.ExactBlindClock != o.ExactBlindClock || s.StableAdvantageInference != o.StableAdvantageInference ||
		!transfer && (s.Width != o.Width || s.Blocks != o.Blocks || s.StructuredAdvantage != o.StructuredAdvantage) ||
		!o.DirectAdvantage && (s.DirectAdvantage || w != sw || b != sb) {
		return fmt.Errorf("continuation needs a Chip EV cohort with the same rules, checkpoint shapes and bucket")
	}
	return nil
}

func (o *runSetup) copyChipParent(ctx context.Context, source *objectstore.Store) error {
	p := o.options.ChipParent
	artifacts := p.artifacts()
	var shards int
	for _, a := range artifacts {
		if strings.HasSuffix(a.Name, ".parquet") {
			shards++
			o.usedBytes += a.Bytes
		}
	}
	if o.usedBytes > int64(o.options.DatasetMiB)<<20 {
		return fmt.Errorf("parent regret requires more than the child dataset budget")
	}
	err := cfr.Parallel(ctx, len(artifacts), 4, func(ctx context.Context, i int) error {
		return o.objects.CopyVerified(ctx, source, artifacts[i])
	})
	if err != nil {
		return fmt.Errorf("copy Chip EV parent %s G%d: %w", p.Run, p.Generation, err)
	}
	o.artifacts = make(map[string]ledger.Artifact, len(artifacts))
	for _, a := range artifacts {
		o.objects.Register(a)
		o.artifacts[a.Name] = a
	}
	log.Printf("Chip EV parent %s G%d: verified and copied %d checkpoints and %d fresh regret shards", p.Run, p.Generation,
		len(artifacts)-shards, shards)
	return nil
}

func (o Options) cohortStart(objects *objectstore.Store) []*PopulationMember {
	p := o.ChipParent
	if p == nil {
		return fixedFounders(o.PopulationSize)
	}
	out := make([]*PopulationMember, len(p.Lines))
	for i, l := range p.Lines {
		model := func(a ledger.Artifact, head string) *wire.Trained {
			return &wire.Trained{Model: &wire.Model{Id: a.Digest, Path: objects.Ref(a.Name), Head: head,
				ExactBlindClock: o.ExactBlindClock, StableAdvantageInference: head == "advantage" && o.StableAdvantageInference}}
		}
		replay := PopulationReplay{Generation: p.Generation, Rows: l.Rows}
		for _, a := range l.Regret {
			replay.Shards = append(replay.Shards, objects.Ref(a.Name))
		}
		out[i] = &PopulationMember{ID: memberID(p.Generation, fmt.Sprintf("learner-%02d", i)),
			Lineage: fmt.Sprintf("line-%02d", i), Origin: "chip-parent",
			Advantage: model(l.Advantage, "advantage"),
			Replay:    []PopulationReplay{replay}}
		if l.Student.Name != "" {
			out[i].Advantage = model(l.Student, "advantage")
		}
		out[i].Advantage.Model.Architecture = o.advantageArchitecture()
		if !o.DirectAdvantage {
			out[i].Policy = model(l.Policy, "policy")
		}
	}
	return out
}

// Include the private copy of the parent in retention, without passing it
// off as a training generation in this run.
func (o Options) chipRetentionHistory(history []Generation, objects *objectstore.Store) []Generation {
	if o.ChipParent == nil {
		return history
	}
	p := &PopulationReport{FixedCohort: true}
	for _, m := range o.cohortStart(objects) {
		p.Candidates = append(p.Candidates, &PopulationCandidate{Member: m})
	}
	return append([]Generation{{Iteration: o.baseGeneration(), Population: p}}, history...)
}
