package lab

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"log"
	"math/rand"
	"os"
	"path/filepath"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/ledger"
	"pokerlab/internal/objectstore"
	"pokerlab/internal/wire"
)

const structuredAdvantageArchitecture = "advantage-structured-v1"
const legacyPortableArchitecture = "poker-transformer-v1"

func (o Options) advantageArchitecture() string {
	if o.StructuredAdvantage {
		return structuredAdvantageArchitecture
	}
	return ""
}

func structuredParentName(generation, line int) string {
	return fmt.Sprintf("transferred-g%04d-line-%02d.pt", generation, line)
}

type transferReceipt struct {
	TeacherSHA string  `json:"teacher_sha256"`
	StudentSHA string  `json:"student_sha256"`
	Steps      int     `json:"steps"`
	Heldout    int     `json:"heldout_rows"`
	RawError   float64 `json:"max_regret_error"`
	ProbError  float64 `json:"max_probability_error"`
}

func (t transferReceipt) valid() bool {
	return curveDigest(t.TeacherSHA) && curveDigest(t.StudentSHA) && t.TeacherSHA != t.StudentSHA &&
		t.Steps >= 0 && t.Steps <= 32 && t.Heldout >= 256 && t.Heldout <= 512 &&
		t.RawError >= 0 && t.RawError <= 2e-5 && t.ProbError >= 0 && t.ProbError <= 2e-3
}

// Transfer is performed before the child ledger is published. The five
// students and the checked source pins are committed in one transaction.
// The archive namespace is outside both runs' automatic retention.
func (o *runSetup) transferChipParent(ctx context.Context, source *objectstore.Store) error {
	ctx, cancel := context.WithTimeout(ctx, 10*time.Minute)
	defer cancel()
	p := o.options.ChipParent
	frozen, err := loadFixedPrefix(ctx, p.Run, p.Generation)
	if err != nil {
		return err
	}
	archiveID := fmt.Sprintf("archive-%s-g%04d", filepath.Base(o.dir), p.Generation)
	archive, err := objectstore.Open(ctx, archiveID, o.options.ArtifactBucket, false)
	if err != nil {
		return err
	}
	type entry struct {
		Line    string          `json:"line"`
		Model   *wire.Model     `json:"model"`
		Teacher ledger.Artifact `json:"teacher"`
		Student ledger.Artifact `json:"student"`
		Checked transferReceipt `json:"preservation"`
	}
	index := struct {
		Format     string            `json:"format"`
		Run        string            `json:"source_run"`
		Generation int               `json:"generation"`
		Rules      poker.Rules       `json:"rules"`
		Originals  []ledger.Artifact `json:"original_weights"`
		Lines      []entry           `json:"lines"`
	}{Format: "pokerlab-teacher-archive-v1", Run: p.Run, Generation: p.Generation, Rules: frozen.rules}
	for _, g := range frozen.history[max(0, len(frozen.history)-retainedCohortWeights):] {
		for _, c := range g.Population.Candidates {
			model := c.Member.Advantage.GetModel()
			a := frozen.artifacts[source.Name(model.GetPath())]
			if a.Digest != model.GetId() || a.Bytes <= 0 {
				return fmt.Errorf("missing retained original G%d checkpoint", g.Iteration)
			}
			if err := archive.CopyVerified(ctx, source, a); err != nil {
				return err
			}
			index.Originals = append(index.Originals, a)
		}
	}
	sign := func(a ledger.Artifact) (*wire.ArtifactLink, error) {
		source.Register(a)
		return source.Download(ctx, source.Ref(a.Name))
	}
	for i := range p.Lines {
		line := &p.Lines[i]
		weight, err := sign(line.Advantage)
		if err != nil {
			return err
		}
		seed := poker.Seed(o.options.Seed, 1064, uint64(p.Generation), uint64(i)) & (1<<63 - 1)
		order := rand.New(rand.NewSource(int64(seed))).Perm(len(line.Regret))
		shards := make([]*wire.ArtifactLink, 0, 8)
		for _, j := range order[:min(8, len(order))] {
			link, err := sign(line.Regret[j])
			if err != nil {
				return err
			}
			shards = append(shards, link)
		}
		model := &wire.Model{Id: weight.Sha256, Head: "advantage", ExactBlindClock: true, StableAdvantageInference: true}
		oldName := fmt.Sprintf("portable-g%04d-line-%02d.pt", p.Generation, i)
		currName := structuredParentName(p.Generation, i)
		oldStage, err := archive.Stage(ctx, oldName)
		if err != nil {
			return err
		}
		defer archive.CleanupStage(context.WithoutCancel(ctx), oldStage)
		currStage, err := o.objects.Stage(ctx, currName)
		if err != nil {
			return err
		}
		defer o.objects.CleanupStage(context.WithoutCancel(ctx), currStage)
		raw, err := json.Marshal(map[string]any{"model": model, "weight": weight, "rules": frozen.rules,
			"shards": shards, "seed": seed, "threads": o.options.TorchThreads,
			"teacher_upload": oldStage.PutURL, "student_upload": currStage.PutURL})
		if err != nil {
			return err
		}
		cmd := neuralCommand(ctx, o.options.Python, "-m", "neural_agent.migrate_advantage")
		cmd.Stdin, cmd.Stderr = bytes.NewReader(raw), os.Stderr
		result, err := cmd.Output()
		if err != nil {
			return fmt.Errorf("offline model transfer for line-%02d: %w", i, err)
		}
		var receipt transferReceipt
		if err := json.Unmarshal(result, &receipt); err != nil || !receipt.valid() {
			return fmt.Errorf("invalid model transfer receipt for line-%02d", i)
		}
		teacher, err := archive.CommitUpload(ctx, oldStage, oldName, receipt.TeacherSHA)
		if err != nil {
			return err
		}
		student, err := o.objects.CommitUpload(ctx, currStage, currName, receipt.StudentSHA)
		if err != nil {
			return err
		}
		line.Student = student
		o.artifacts[student.Name] = student
		o.objects.Register(student)
		model.Id, model.Path, model.Architecture = teacher.Digest, archive.Ref(teacher.Name), legacyPortableArchitecture
		index.Lines = append(index.Lines, entry{fmt.Sprintf("line-%02d", i), model, teacher, student, receipt})
		log.Printf("line-%02d transfer: %d held-out rows, %d teacher steps, max regret %.4g / probability %.4g",
			i, receipt.Heldout, receipt.Steps, receipt.RawError, receipt.ProbError)
	}
	payload, err := json.MarshalIndent(index, "", "  ")
	if err != nil {
		return err
	}
	name := "teacher-archive.json"
	path := filepath.Join(o.dir, name)
	if err := os.WriteFile(path, payload, 0644); err != nil {
		return err
	}
	a := ledger.Artifact{Name: name, Digest: fmt.Sprintf("%x", sha256.Sum256(payload)), Bytes: int64(len(payload))}
	if err := archive.PutFile(ctx, path, a); err != nil {
		return err
	}
	if err := archive.Verify(ctx, a); err != nil {
		return err
	}
	log.Printf("portable teacher archive: %s SHA256 %s", archive.Ref(name), a.Digest)
	return nil
}
