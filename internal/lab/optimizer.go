package lab

import (
	"context"
	"encoding/hex"
	"fmt"
	"log"
	"time"

	"pokerlab/internal/ledger"
	"pokerlab/internal/objectstore"
	"pokerlab/internal/wire"
)

type optimizerAttempt struct {
	run          *run
	task         ledger.Task
	stage        objectstore.Stage
	latest       ledger.TrainingCheckpoint
	total, every int32
	planID       string
}

func optimizerName(key string, attempt int, step int32) string {
	return fmt.Sprintf("%s-a%04d-s%010d.optimizer.pt", key, attempt, step)
}

func (o *optimizerAttempt) configure(ctx context.Context, job *wire.Training) error {
	if job.GetSteps() != o.total || job.GetCheckpointEvery() != o.every || o.every <= 0 {
		return fmt.Errorf("optimizer checkpoint budget does not match the pinned fit plan for %s", o.task.Key)
	}
	job.CheckpointUploadUrl, job.PlanId = o.stage.PutURL, o.planID
	cp := o.latest
	if cp == (ledger.TrainingCheckpoint{}) {
		return nil
	}
	if cp.Attempt <= 0 || cp.Attempt >= o.task.Attempt || cp.Step <= 0 || cp.Step > o.total ||
		(cp.Step != o.total && cp.Step%o.every != 0) || cp.Name != optimizerName(o.task.Key, cp.Attempt, cp.Step) {
		return fmt.Errorf("invalid persisted optimizer checkpoint for %s", o.task.Key)
	}
	link, err := o.run.objects.VerifiedDownload(ctx, cp.Artifact)
	if err != nil {
		return fmt.Errorf("verify optimizer checkpoint for %s at step %d: %w", o.task.Key, cp.Step, err)
	}
	job.ResumeCheckpoint, job.ResumeStep = link, cp.Step
	log.Printf("train %s: resuming optimizer from step %d/%d", o.task.Key, cp.Step, o.total)
	return nil
}

func (o *optimizerAttempt) nextCheckpoint() int64 {
	from, every := int64(o.latest.Step), int64(o.every)
	return min(int64(o.total), from+every-from%every)
}

func (o *optimizerAttempt) commit(ctx context.Context, event *wire.TrainingCheckpoint) error {
	from, next := int64(o.latest.Step), o.nextCheckpoint()
	sha := event.GetSha256()
	hash, err := hex.DecodeString(sha)
	if from >= next || int64(event.GetStep()) != next || err != nil || len(hash) != 32 || hex.EncodeToString(hash) != sha {
		return fmt.Errorf("unexpected optimizer checkpoint for %s (step %d, expected %d)", o.task.Key, event.GetStep(), next)
	}
	name := optimizerName(o.task.Key, o.task.Attempt, event.GetStep())
	a, err := o.run.objects.CommitUpload(ctx, o.stage, name, sha)
	if err != nil {
		return fmt.Errorf("publish optimizer checkpoint for %s at step %d: %w", o.task.Key, event.GetStep(), err)
	}
	cp := ledger.TrainingCheckpoint{Attempt: o.task.Attempt, Step: event.GetStep(), Artifact: a}
	if err := o.run.store.SaveTrainingCheckpoint(ctx, o.task, cp); err != nil {
		return err
	}
	previous := o.latest
	o.latest = cp
	o.remove(ctx, previous)
	log.Printf("train %s: optimizer checkpoint step %d committed", o.task.Key, cp.Step)
	return nil
}

func (o *optimizerAttempt) remove(ctx context.Context, cp ledger.TrainingCheckpoint) {
	if cp.Step <= 0 || cp.Name != optimizerName(o.task.Key, cp.Attempt, cp.Step) {
		return
	}
	ctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 4*time.Second)
	defer cancel()
	if err := o.run.objects.RemoveArtifact(ctx, cp.Name); err != nil {
		log.Printf("could not remove superseded optimizer checkpoint %s: %v", cp.Name, err)
	}
}
