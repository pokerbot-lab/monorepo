package lab

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"pokerlab/internal/ledger"
	"pokerlab/internal/objectstore"
	"pokerlab/internal/wire"
)

type FrozenPrefix struct {
	Source    string `json:"source_run"`
	Through   int    `json:"through_generation"`
	SHA256    string `json:"sha256"`
	Extension bool   `json:"extended_completed_run,omitempty"`
}

func (p FrozenPrefix) valid(iterations int) bool {
	digest, err := hex.DecodeString(p.SHA256)
	return supervisedRunID.MatchString(p.Source) && p.Through > 0 && p.Through < iterations &&
		err == nil && len(digest) == sha256.Size
}

type ForkOptions struct {
	Source, Directory     string
	Through               int
	ExtendTo              int
	TrainingOpponentShare float64
	AdvantageReplayCap    int64
}

type ForkResult struct {
	ID        string       `json:"run_id"`
	Directory string       `json:"directory"`
	Prefix    FrozenPrefix `json:"frozen_prefix"`
}

// ForkRun prepares a new run without training or changing the source.
// A branch either changes the scripted seat share/replay cap after an
// earlier prefix, or extends the entire completed run without changing its recipe.
func ForkRun(ctx context.Context, requested ForkOptions) (ForkResult, error) {
	var result ForkResult
	if !supervisedRunID.MatchString(requested.Source) || requested.Through < 0 || requested.ExtendTo < 0 ||
		requested.Through == 0 && requested.ExtendTo == 0 || requested.Directory == "" ||
		!(requested.TrainingOpponentShare >= 0 && requested.TrainingOpponentShare <= 1) ||
		requested.AdvantageReplayCap < 0 || requested.AdvantageReplayCap > 1<<40 {
		return result, fmt.Errorf("invalid source run, prefix length, directory, opponent share or replay cap")
	}
	dsn := os.Getenv("POKERLAB_POSTGRES_DSN")
	if dsn == "" || !objectstore.Requested() {
		return result, fmt.Errorf("fork-run requires Postgres and MinIO")
	}
	sourceLedger, err := ledger.Open(ctx, dsn)
	if err != nil {
		return result, err
	}
	defer sourceLedger.Close()
	if err := sourceLedger.Own(ctx, requested.Source); err != nil {
		return result, err
	}
	source, err := sourceLedger.Load(ctx)
	if err != nil {
		return result, err
	}
	var branch runSetup
	if err := json.Unmarshal(source.Options, &branch.options); err != nil {
		return result, err
	}
	o := &branch.options
	if source.State != "complete" || source.Iteration != o.Iterations ||
		source.Version != recoveryVersionFor(*o) || o.ArtifactBucket != objectstore.Bucket() ||
		o.valueEnabled() || o.PopulationSize != 0 {
		return result, fmt.Errorf("fork requires a compatible complete MinIO rollout run")
	}
	through, err := forkTrainingPlan(o, requested)
	if err != nil {
		return result, err
	}
	if err := json.Unmarshal(source.Rules, &branch.rules); err != nil {
		return result, err
	}
	if err := branch.rules.Validate(); err != nil {
		return result, err
	}
	history, err := sourceLedger.Generations(ctx)
	if err != nil {
		return result, err
	}
	if len(history) != source.Iteration {
		return result, fmt.Errorf("source generation ledger is inconsistent")
	}
	history = history[:through]
	committed, err := sourceLedger.Artifacts(ctx)
	if err != nil {
		return result, err
	}
	known := make(map[string]ledger.Artifact, len(committed))
	for _, a := range committed {
		if _, ok := known[a.Name]; ok {
			return result, fmt.Errorf("ambiguous source artifact %q", a.Name)
		}
		known[a.Name] = a
	}
	from, err := objectstore.Open(ctx, source.ID, o.ArtifactBucket, false)
	if err != nil {
		return result, err
	}
	o.Directory, err = filepath.Abs(requested.Directory)
	if err != nil {
		return result, err
	}
	if err := os.MkdirAll(o.Directory, 0755); err != nil {
		return result, err
	}
	branch.dir, err = os.MkdirTemp(o.Directory, "run-")
	if err != nil {
		return result, err
	}
	id := filepath.Base(branch.dir)
	branch.objects, err = objectstore.Open(ctx, id, o.ArtifactBucket, false)
	if err != nil {
		return result, err
	}
	rewritten, selected, err := rewriteFrozenPrefix(history, known, from.Name, branch.objects.Ref)
	if err != nil {
		return result, err
	}
	var artifacts []ledger.Artifact
	var names []string
	for name := range selected {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		artifacts = append(artifacts, selected[name])
	}
	digest := frozenPrefixDigest(history, artifacts)
	prefix := FrozenPrefix{Source: source.ID, Through: through, SHA256: digest, Extension: requested.ExtendTo != 0}
	o.FrozenPrefix = &prefix
	if err := o.validate(); err != nil {
		return result, err
	}
	branch.artifacts = selected
	if err := branch.loadHistory(rewritten); err != nil {
		return result, err
	}
	options, err := json.Marshal(o)
	if err != nil {
		return result, err
	}
	target, err := ledger.Open(ctx, dsn)
	if err != nil {
		return result, err
	}
	defer target.Close()
	if err := target.Own(ctx, id); err != nil {
		return result, err
	}
	for _, a := range artifacts {
		if err := branch.objects.CopyVerified(ctx, from, a); err != nil {
			return result, fmt.Errorf("copy frozen artifact %s into %s: %w", a.Name, id, err)
		}
	}
	if err := target.CreateFork(ctx, ledger.Run{ID: id, Version: recoveryVersionFor(*o), Directory: branch.dir,
		Options: options, Rules: source.Rules}, source.ID, names, rewritten); err != nil {
		return result, err
	}
	return ForkResult{ID: id, Directory: branch.dir, Prefix: prefix}, nil
}

func forkTrainingPlan(o *Options, f ForkOptions) (int, error) {
	if f.ExtendTo != 0 {
		from := o.Iterations
		if f.ExtendTo <= from || f.ExtendTo > 64 || f.Through != 0 && f.Through != from ||
			f.TrainingOpponentShare != 0 || f.AdvantageReplayCap != 0 ||
			o.TrainingOpponentShare != 0 || o.AdvantageCurrentReplayCap != 0 || o.BatchProfileRoots != 0 {
			return 0, fmt.Errorf("extension requires the entire completed prefix, a later generation up to 64, and an unchanged rollout recipe without replay caps, scripted opponents or a final-only batch profile")
		}
		o.Iterations = f.ExtendTo
		return from, nil
	}
	if f.Through < 1 || f.Through >= o.Iterations || o.hasTrainingOpponents(f.Through) || o.capsAdvantageReplay(f.Through) {
		return 0, fmt.Errorf("fork requires an earlier prefix without scripted opponents or replay caps")
	}
	o.TrainingOpponentShare, o.TrainingOpponentStart = f.TrainingOpponentShare, 0
	o.AdvantageCurrentReplayCap = f.AdvantageReplayCap
	if o.TrainingOpponentShare > 0 {
		o.TrainingOpponentStart = f.Through + 1
	}
	return f.Through, nil
}

func frozenPrefixDigest(history [][]byte, artifacts []ledger.Artifact) string {
	h := sha256.New()
	encoder := json.NewEncoder(h)
	_ = encoder.Encode(history)
	_ = encoder.Encode(artifacts)
	return hex.EncodeToString(h.Sum(nil))
}

func rewriteFrozenPrefix(history [][]byte, known map[string]ledger.Artifact, nameOf, toRef func(string) string,
) ([][]byte, map[string]ledger.Artifact, error) {
	selected := make(map[string]ledger.Artifact)
	replace := func(ref, ext, id string) (string, error) {
		name := nameOf(ref)
		a, ok := known[name]
		if !ok || name == "" || !strings.HasSuffix(name, ext) || id != "" && a.Digest != id {
			return "", fmt.Errorf("uncommitted or mismatched prefix artifact %q", ref)
		}
		selected[name] = a
		return toRef(name), nil
	}
	checkpoint := func(m *wire.Model) error {
		if m.GetId() == "" {
			return fmt.Errorf("missing prefix checkpoint ID")
		}
		var err error
		m.Path, err = replace(m.Path, ".pt", m.Id)
		return err
	}
	out := make([][]byte, 0, len(history))
	for i, record := range history {
		var g Generation
		if err := json.Unmarshal(record, &g); err != nil {
			return nil, nil, err
		}
		if g.Iteration != i+1 || g.Value != nil || len(g.RegretShards) == 0 || len(g.StrategyShards) == 0 {
			return nil, nil, fmt.Errorf("invalid frozen rollout generation %d", i+1)
		}
		models := []*wire.Model{g.Advantage.GetModel(), g.Policy.GetModel()}
		if g.League != nil {
			for _, members := range [][]LeagueMember{g.League.Before, g.League.After} {
				for _, member := range members {
					models = append(models, member.Model)
				}
			}
		}
		if g.Crossover != nil {
			models = append(models, g.Crossover.Child.GetModel(), g.Crossover.Control.GetModel())
		}
		for _, m := range models {
			if err := checkpoint(m); err != nil {
				return nil, nil, err
			}
		}
		for _, shards := range [][]string{g.RegretShards, g.StrategyShards} {
			for j, ref := range shards {
				var err error
				shards[j], err = replace(ref, ".parquet", "")
				if err != nil {
					return nil, nil, err
				}
			}
		}
		data, err := json.Marshal(g)
		if err != nil {
			return nil, nil, err
		}
		out = append(out, data)
	}
	return out, selected, nil
}
