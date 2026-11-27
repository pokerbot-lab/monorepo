package lab

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net"
	"os"
	"path/filepath"
	"regexp"
	"syscall"
	"time"
)

const apiReferenceEnv = "POKERLAB_API_HANDOFF"

var supervisedRunID = regexp.MustCompile(`^run-[0-9]+$`)

type apiReference struct {
	ID string `json:"run_id"`
}

// The child publishes its identity after the Postgres setup, before issuing
// tasks or starting workers. A normal run has no handoff file.
func publishAPIReference(dir string, opt Options, durable bool) error {
	path := os.Getenv(apiReferenceEnv)
	if path == "" {
		return nil
	}
	if !durable {
		return fmt.Errorf("API supervisor requires POKERLAB_POSTGRES_DSN")
	}
	id := filepath.Base(dir)
	if !supervisedRunID.MatchString(id) {
		return fmt.Errorf("invalid supervised run ID")
	}
	if opt.Python == "" || opt.Traverser == "attach" {
		_, port, _ := net.SplitHostPort(opt.GRPC)
		if port == "" || port == "0" {
			return fmt.Errorf("supervised runs with external workers require a fixed --grpc port")
		}
	}
	return writeJSON(path, apiReference{ID: id})
}

func readAPIReference(path, expected string) (string, error) {
	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) && expected != "" {
		return expected, nil
	}
	if err != nil {
		return "", err
	}
	var ref apiReference
	if err := json.Unmarshal(data, &ref); err != nil {
		return "", err
	}
	if !supervisedRunID.MatchString(ref.ID) || expected != "" && expected != ref.ID {
		return "", fmt.Errorf("API supplied the wrong run ID")
	}
	return ref.ID, nil
}

func SuperviseAPI(ctx context.Context, runID string, flags []string, restarts int) error {
	if restarts < 1 || restarts > 8 {
		return fmt.Errorf("API supervisor requires 1..8 restarts")
	}
	if os.Getenv("POKERLAB_POSTGRES_DSN") == "" {
		return fmt.Errorf("--api-restarts requires POKERLAB_POSTGRES_DSN")
	}
	if runID != "" && !supervisedRunID.MatchString(runID) {
		return fmt.Errorf("invalid --resume ID for API supervisor")
	}
	binary, err := os.Executable()
	if err != nil {
		return err
	}
	state, err := os.MkdirTemp("", "pokerlab-supervisor-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(state) // This private temporary directory belongs to the supervisor.
	reference := filepath.Join(state, "run.json")

	delay := 250 * time.Millisecond
	for attempt := 0; ; attempt++ {
		args := append([]string{"run"}, flags...)
		if runID != "" {
			args = append(args, "--resume="+runID)
		}
		cmd := ownedCommand(ctx, binary, args...)
		cmd.Env = append(os.Environ(), apiReferenceEnv+"="+reference)
		cmd.Cancel = func() error { return cmd.Process.Signal(syscall.SIGTERM) }
		cmd.WaitDelay = 10 * time.Second
		cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
		if err := cmd.Start(); err != nil {
			return err
		}
		log.Printf("API supervisor: started API pid %d (launch %d)", cmd.Process.Pid, attempt+1)
		waitErr := cmd.Wait()
		if ctx.Err() != nil {
			if errors.Is(ctx.Err(), context.Canceled) {
				return nil // A requested shutdown is not a crash.
			}
			return ctx.Err()
		}
		if waitErr == nil {
			return nil
		}
		runID, err = readAPIReference(reference, runID)
		if err != nil {
			return fmt.Errorf("API exited before its run could be identified: %w (%v)", waitErr, err)
		}
		if attempt >= restarts {
			return fmt.Errorf("API supervisor exhausted %d restarts for %s: %w", restarts, runID, waitErr)
		}
		log.Printf("API supervisor: resuming %s in %s after %v", runID, delay, waitErr)
		timer := time.NewTimer(delay)
		select {
		case <-timer.C:
		case <-ctx.Done():
			timer.Stop()
			if errors.Is(ctx.Err(), context.Canceled) {
				return nil
			}
			return ctx.Err()
		}
		delay = min(5*time.Second, 2*delay)
	}
}
