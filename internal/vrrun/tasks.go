package vrrun

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"regexp"
	"time"

	"pokerlab/internal/ledger"
	"pokerlab/internal/objectstore"
	"pokerlab/internal/vr"
	"pokerlab/internal/vrwire"
	"pokerlab/internal/wire"
)

var shaRE = regexp.MustCompile(`^[0-9a-f]{64}$`)

// Large logical batches can run for hours. PUT links address only
// attempt-specific staging keys and are not usable on sealed artifacts.
const fitUploadTTL = 24 * time.Hour

type store struct {
	db      *ledger.Store
	objects *objectstore.Store
	scratch string
}

func planHash(inputs any) (string, error) {
	raw, err := json.Marshal(inputs)
	if err != nil {
		return "", err
	}
	return fmt.Sprintf("%x", sha256.Sum256(raw)), nil
}

func (s store) verify(a ledger.Artifact) error {
	if a.Name == "" || !shaRE.MatchString(a.Digest) || a.Bytes < 1 {
		return fmt.Errorf("invalid immutable VR artifact receipt")
	}
	return nil
}

func vrlink(link *wire.ArtifactLink) *vrwire.Link {
	return &vrwire.Link{Url: link.Url, Sha256: link.Sha256, Size: link.Size}
}

func (s store) download(ctx context.Context, a ledger.Artifact) (*vrwire.Link, error) {
	if err := s.verify(a); err != nil {
		return nil, err
	}
	s.objects.Register(a)
	link, err := s.objects.Download(ctx, s.objects.Ref(a.Name))
	if err != nil {
		return nil, err
	}
	return vrlink(link), nil
}

func (s store) failure(ctx context.Context, t ledger.Task, err error) {
	ctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
	defer cancel()
	_ = s.db.Fail(ctx, t, err.Error())
}

// localTask checkpoints a coordinator-produced schedule or shard. Temporary
// bytes are private to the coordinator and always removed.
func (s store) localTask(ctx context.Context, key, suffix string, inputs any,
	write func(*os.File) (any, string, int64, error),
) (_ ledger.Task, retErr error) {
	hash, err := planHash(inputs)
	if err != nil {
		return ledger.Task{}, err
	}
	t, err := s.db.Begin(ctx, key, "traverse", hash)
	if err != nil {
		return ledger.Task{}, err
	}
	if t.Done {
		return t, s.verify(t.Artifact)
	}
	defer func() {
		if retErr != nil {
			s.failure(ctx, t, retErr)
		}
	}()
	f, err := os.CreateTemp(s.scratch, "vr-staging-")
	if err != nil {
		return t, err
	}
	defer os.Remove(f.Name())
	body, sha, size, werr := write(f)
	cerr := f.Close()
	if werr != nil {
		return t, werr
	}
	if cerr != nil {
		return t, cerr
	}
	name := fmt.Sprintf("%s-a%04d.%s", t.Key, t.Attempt, suffix)
	a := ledger.Artifact{Name: name, Digest: sha, Bytes: size}
	if err := s.verify(a); err != nil {
		return t, err
	}
	result, err := json.Marshal(body)
	if err != nil {
		return t, err
	}
	if err := s.objects.PutFile(ctx, f.Name(), a); err != nil {
		return t, err
	}
	if err := s.objects.Verify(ctx, a); err != nil {
		return t, err
	}
	if err := s.db.Complete(ctx, t, a, result); err != nil {
		return t, err
	}
	t.Artifact, t.Result, t.Done = a, result, true
	return t, nil
}

type stages struct {
	output, optimizer string
	resume            *vrwire.Link
	step              int32
	plan              string
}

func (s store) workerTask(ctx context.Context, w *Worker, key, suffix string, inputs any,
	steps, interval int, build func(stages) (*vrwire.Request, error),
	progress func(*vrwire.Progress), validate func(*vrwire.Result) error,
) (ledger.Task, error) {
	return s.workerTaskWithLimit(ctx, w, key, suffix, inputs, steps, interval, false, build, progress, validate)
}

// An upper-bound fit (manual Π) counts distinct observations on the worker.
// Its receipt must still account for every scheduled checkpoint.
func (s store) workerTaskWithLimit(ctx context.Context, w *Worker, key, suffix string, inputs any,
	steps, interval int, bounded bool, build func(stages) (*vrwire.Request, error),
	progress func(*vrwire.Progress), validate func(*vrwire.Result) error,
) (_ ledger.Task, retErr error) {
	hash, err := planHash(inputs)
	if err != nil {
		return ledger.Task{}, err
	}
	t, err := s.db.Begin(ctx, key, "train", hash)
	if err != nil {
		return ledger.Task{}, err
	}
	if t.Done {
		return t, s.verify(t.Artifact)
	}
	defer func() {
		if retErr != nil {
			s.failure(ctx, t, retErr)
		}
	}()
	name := fmt.Sprintf("%s-a%04d.%s", t.Key, t.Attempt, suffix)
	out, err := s.objects.StageFor(ctx, name, fitUploadTTL)
	if err != nil {
		return t, err
	}
	defer s.objects.CleanupStage(ctx, out)
	slot := stages{output: out.PutURL, step: t.Checkpoint.Step, plan: hash}
	if t.Checkpoint.Step > 0 {
		if t.Checkpoint.Attempt >= t.Attempt || interval < 1 || int(t.Checkpoint.Step) > steps ||
			int(t.Checkpoint.Step)%interval != 0 {
			return t, fmt.Errorf("persisted VR checkpoint is outside the fit plan")
		}
		link, err := s.objects.VerifiedDownload(ctx, t.Checkpoint.Artifact)
		if err != nil {
			return t, err
		}
		slot.resume = vrlink(link)
	}
	last := t.Checkpoint
	var onCheckpoint func(*vrwire.Checkpoint) error
	if interval > 0 {
		stage, err := s.objects.StageFor(ctx, name+".optimizer", fitUploadTTL)
		if err != nil {
			return t, err
		}
		defer s.objects.CleanupStage(ctx, stage)
		slot.optimizer = stage.PutURL
		onCheckpoint = func(c *vrwire.Checkpoint) error {
			step := int(c.GetStep())
			if step != int(last.Step)+interval || step > steps || !shaRE.MatchString(c.GetSha256()) {
				return fmt.Errorf("invalid VR optimizer checkpoint receipt")
			}
			checkpointName := fmt.Sprintf("%s-s%06d.optimizer.pt", name, step)
			a, err := s.objects.CommitUpload(ctx, stage, checkpointName, c.Sha256)
			if err != nil {
				return err
			}
			cp := ledger.TrainingCheckpoint{Attempt: t.Attempt, Step: c.Step, Artifact: a}
			if err := s.db.SaveTrainingCheckpoint(ctx, t, cp); err != nil {
				return err
			}
			prior := last.Name
			last = cp
			if prior != "" {
				_ = s.objects.RemoveArtifact(ctx, prior)
			}
			return nil
		}
	}
	req, err := build(slot)
	if err != nil {
		return t, err
	}
	evt, err := w.call(ctx, req, progress, onCheckpoint)
	if err != nil {
		return t, err
	}
	r := evt.GetResult()
	actual := steps
	if bounded {
		actual = int(r.GetSteps())
	}
	if actual < int(slot.step) || actual > steps || actual < 0 ||
		!shaRE.MatchString(r.GetSha256()) || interval > 0 && int(last.Step) != actual/interval*interval {
		return t, fmt.Errorf("incomplete VR worker receipt")
	}
	if err := validate(r); err != nil {
		return t, err
	}
	result, err := json.Marshal(r)
	if err != nil {
		return t, err
	}
	a, err := s.objects.CommitUpload(ctx, out, name, r.Sha256)
	if err != nil {
		return t, err
	}
	if err := s.db.Complete(ctx, t, a, result); err != nil {
		return t, err
	}
	if last.Name != "" {
		_ = s.objects.RemoveArtifact(ctx, last.Name)
	}
	t.Artifact, t.Result, t.Done = a, result, true
	return t, nil
}

type sealedShard struct {
	Artifact ledger.Artifact `json:"artifact"`
	Receipt  vr.ShardReceipt `json:"receipt"`
}

func (s store) signedShards(ctx context.Context, shards []sealedShard) ([]*vrwire.Shard, error) {
	out := make([]*vrwire.Shard, 0, len(shards))
	for _, row := range shards {
		link, err := s.download(ctx, row.Artifact)
		if err != nil {
			return nil, err
		}
		receipt, err := json.Marshal(row.Receipt)
		if err != nil {
			return nil, err
		}
		out = append(out, &vrwire.Shard{File: link, Receipt: receipt})
	}
	return out, nil
}
