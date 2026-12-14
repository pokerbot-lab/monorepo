package vrrun

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/minio/minio-go/v7"
	poker "github.com/pokerbot-lab/poker-core/game"
	"golang.org/x/sys/unix"

	"pokerlab/internal/ledger"
	"pokerlab/internal/vr"
	"pokerlab/internal/vrwire"
)

const (
	playgroundBundle  = "pokerlab-vr-playground-v1"
	playgroundOutput  = "masked-probabilities:f32[B,6]"
	playgroundMaxSize = 64 << 20
)

type PlaygroundExport struct {
	Run, Directory, Python string
	Iteration, Every, From int
	Agent                  int
	MinFree                uint64
}

type playgroundIdentity struct {
	Bundle          string      `json:"bundle"`
	Run             string      `json:"run"`
	Iteration       int         `json:"iteration"`
	PolicyIteration int         `json:"policy_iteration"`
	Agent           int         `json:"agent,omitempty"`
	CFROffset       int         `json:"cfr_offset,omitempty"`
	Observation     string      `json:"observation"`
	Output          string      `json:"output"`
	PlanSHA         string      `json:"plan_sha256"`
	CumulativeSHA   string      `json:"cumulative_sha256"`
	InstantSHA      string      `json:"instant_sha256"`
	Alpha           float64     `json:"alpha"`
	Rules           poker.Rules `json:"rules"`
}

type playgroundSeal struct {
	Model  json.RawMessage `json:"model"`
	SHA256 string          `json:"sha256"`
	Bytes  int64           `json:"bytes"`
}

func DefaultPlaygroundArchive() (string, error) {
	dir := os.Getenv("POKERLAB_PLAYGROUND_VR_ARCHIVE")
	if dir == "" {
		dir = os.Getenv("XDG_DATA_HOME")
		if dir == "" {
			home, err := os.UserHomeDir()
			if err != nil {
				return "", err
			}
			dir = filepath.Join(home, ".local", "share")
		}
		dir = filepath.Join(dir, "pokerlab", "playground-vr")
	}
	return filepath.Abs(dir)
}

// ExportPlayground writes neither the training ledger nor the training bucket.
// The CPU packer gets only signed GETs and runs outside both VR brokers.
func ExportPlayground(ctx context.Context, dsn, bucket string, opt PlaygroundExport) error {
	if !runIDPattern.MatchString(opt.Run) || dsn == "" || opt.Directory == "" || opt.Python == "" ||
		opt.Iteration < 0 || opt.Iteration >= 1<<31-1 || opt.From < 1 || opt.From >= 1<<31-1 ||
		opt.Agent < 0 || opt.Agent > 3 ||
		opt.Every < 0 || opt.Every > 10000 || opt.Every != 0 && opt.Iteration != 0 {
		return fmt.Errorf("invalid Playground export configuration")
	}
	if opt.Every == 0 {
		path, err := exportPlaygroundPair(ctx, dsn, bucket, opt, opt.Iteration)
		if err == nil {
			log.Printf("vr Playground snapshot: %s", path)
		}
		return err
	}

	ticker := time.NewTicker(20 * time.Second)
	defer ticker.Stop()
	done := make(map[int]bool)
	log.Printf("vr Playground archive watching %s%s every %d iterations in %s", opt.Run, agentSuffix(opt.Agent), opt.Every, opt.Directory)
	for {
		row, _, err := ledger.ReadGeneration(ctx, dsn, opt.Run, vr.Protocol, 0)
		if err != nil {
			if ctx.Err() == nil {
				log.Printf("vr Playground archive: %v", err)
			}
		} else {
			// Start at the most recent eligible generation: catching up on old
			// pins must not let a live generation rotate out.
			for t := row.Iteration / opt.Every * opt.Every; t >= opt.From && ctx.Err() == nil; t -= opt.Every {
				if done[t] {
					continue
				}
				path, err := exportPlaygroundPair(ctx, dsn, bucket, opt, t)
				var response minio.ErrorResponse
				switch {
				case err == nil:
					done[t] = true
					log.Printf("vr Playground archived iteration=%d path=%s", t, path)
				case errors.As(err, &response) && (response.Code == "NoSuchKey" || response.Code == "NotFound"):
					done[t] = true
					log.Printf("vr Playground skipped iteration=%d (weights no longer retained)", t)
				default:
					log.Printf("vr Playground archive iteration=%d: %v", t, err)
				}
			}
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-ticker.C:
		}
	}
}

func exportPlaygroundPair(ctx context.Context, dsn, bucket string, opt PlaygroundExport, iteration int) (string, error) {
	ctx, cancel := context.WithTimeout(ctx, 90*time.Second)
	defer cancel()
	parent := filepath.Join(opt.Directory, opt.Run)
	pathFor := func(t int) string { return filepath.Join(parent, fmt.Sprintf("i%05d%s", t, agentSuffix(opt.Agent))) }
	if iteration > 0 {
		path := pathFor(iteration)
		if _, err := os.Lstat(path); err == nil {
			return path, verifyPlaygroundExport(path, opt.Run, iteration, opt.Agent, nil)
		} else if !errors.Is(err, fs.ErrNotExist) {
			return "", err
		}
	}
	pair, err := readSealedLearner(ctx, dsn, bucket, opt.Run, iteration, opt.Agent)
	if err != nil {
		return "", err
	}
	g := &pair.g
	if pair.rules.ObservationSchema() != poker.ExactClockObservationVersion ||
		pair.rules.PlayersAtStart() != 3 || pair.rules.LevelHands != 0 || pair.rules.Validate() != nil {
		return "", fmt.Errorf("Playground requires the VR 3-Max seconds-clock observation contract")
	}
	model, err := json.Marshal(playgroundIdentity{
		Bundle: playgroundBundle, Run: opt.Run, Iteration: g.Iteration,
		PolicyIteration: g.Iteration + g.Config.League.Offset + 1, Agent: opt.Agent, CFROffset: g.Config.League.Offset,
		Observation: pair.rules.ObservationSchema(), Output: playgroundOutput, PlanSHA: g.PlanSHA,
		CumulativeSHA: g.Weights[learnerHead(opt.Agent, "R")].Digest, InstantSHA: g.Weights[learnerHead(opt.Agent, "r")].Digest,
		Alpha: g.Config.Recipe.Alpha, Rules: pair.rules,
	})
	if err != nil {
		return "", err
	}
	final := pathFor(g.Iteration)
	if _, err := os.Lstat(final); err == nil {
		return final, verifyPlaygroundExport(final, opt.Run, g.Iteration, opt.Agent, model)
	} else if !errors.Is(err, fs.ErrNotExist) {
		return "", err
	}

	if err := os.MkdirAll(parent, 0700); err != nil {
		return "", err
	}
	var space unix.Statfs_t
	if err := unix.Statfs(parent, &space); err != nil {
		return "", err
	}
	if space.Bavail*uint64(space.Bsize) < opt.MinFree+3*playgroundMaxSize {
		return "", fmt.Errorf("insufficient free space on the Playground archive volume (reserve %d GiB)", opt.MinFree>>30)
	}
	dir, err := os.MkdirTemp(parent, ".export-")
	if err != nil {
		return "", err
	}
	defer os.RemoveAll(dir)
	job, err := json.Marshal(struct {
		Model   string            `json:"model"` // sent verbatim into the TorchScript extra file
		Weights []*vrwire.Weights `json:"weights"`
	}{string(model), pair.job.AdvantageHeads})
	if err != nil {
		return "", err
	}
	artifact := filepath.Join(dir, "model.pt")
	cmd := exec.CommandContext(ctx, opt.Python, "-B", "-m", "neural_agent.vr.playground_export", artifact)
	cmd.Stdin = bytes.NewReader(job)
	cmd.Stderr = os.Stderr
	for _, v := range os.Environ() {
		if !strings.HasPrefix(v, "POKERLAB_POSTGRES_DSN=") && !strings.HasPrefix(v, "POKERLAB_S3_") &&
			!strings.HasPrefix(v, "PGPASSWORD=") && !strings.HasPrefix(v, "AWS_") &&
			!strings.HasPrefix(v, "VR_POSTGRES_PASSWORD=") && !strings.HasPrefix(v, "VR_MINIO_PASSWORD=") {
			cmd.Env = append(cmd.Env, v)
		}
	}
	cmd.Env = append(cmd.Env, "CUDA_VISIBLE_DEVICES=")
	if err := cmd.Run(); err != nil {
		return "", fmt.Errorf("CPU Playground export at iteration %d: %w", g.Iteration, err)
	}
	sha, size, err := hashPlaygroundExport(artifact)
	if err != nil {
		return "", err
	}
	receipt, err := json.Marshal(playgroundSeal{model, sha, size})
	if err != nil {
		return "", err
	}
	manifest := filepath.Join(dir, "manifest.json")
	if err := os.WriteFile(manifest, append(receipt, '\n'), 0600); err != nil {
		return "", err
	}
	for _, path := range []string{artifact, manifest, dir} {
		if err := syncPlaygroundExport(path); err != nil {
			return "", err
		}
	}
	if err := unix.Renameat2(unix.AT_FDCWD, dir, unix.AT_FDCWD, final, unix.RENAME_NOREPLACE); err != nil {
		if _, stat := os.Stat(final); stat == nil {
			return final, verifyPlaygroundExport(final, opt.Run, g.Iteration, opt.Agent, model)
		}
		return "", err
	}
	return final, syncPlaygroundExport(parent)
}

func syncPlaygroundExport(path string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	return f.Sync()
}

func hashPlaygroundExport(path string) (string, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", 0, err
	}
	defer f.Close()
	stat, err := f.Stat()
	if err != nil {
		return "", 0, err
	}
	if !stat.Mode().IsRegular() || stat.Size() <= 0 || stat.Size() > playgroundMaxSize {
		return "", 0, fmt.Errorf("invalid Playground artifact size or type")
	}
	h := sha256.New()
	n, err := io.Copy(h, io.LimitReader(f, playgroundMaxSize+1))
	if err != nil || n != stat.Size() {
		return "", 0, fmt.Errorf("cannot hash complete Playground artifact")
	}
	return hex.EncodeToString(h.Sum(nil)), n, nil
}

func verifyPlaygroundExport(path, run string, iteration, agent int, expected []byte) error {
	f, err := os.Open(filepath.Join(path, "manifest.json"))
	if err != nil {
		return err
	}
	defer f.Close()
	var seal playgroundSeal
	var m playgroundIdentity
	if err := json.NewDecoder(io.LimitReader(f, 32768)).Decode(&seal); err != nil {
		return err
	}
	if err := json.Unmarshal(seal.Model, &m); err != nil {
		return err
	}
	if m.Bundle != playgroundBundle || m.Run != run || m.Iteration != iteration || m.Agent != agent ||
		m.CFROffset < 0 || m.CFROffset >= 1<<31-1-iteration || (agent == 0) != (m.CFROffset == 0) ||
		m.PolicyIteration != iteration+m.CFROffset+1 ||
		expected != nil && !bytes.Equal(seal.Model, expected) {
		return fmt.Errorf("Playground export does not match the requested committed model")
	}
	sha, n, err := hashPlaygroundExport(filepath.Join(path, "model.pt"))
	if err != nil {
		return err
	}
	if sha != seal.SHA256 || n != seal.Bytes {
		return fmt.Errorf("Playground export size or SHA-256 mismatch")
	}
	return nil
}
