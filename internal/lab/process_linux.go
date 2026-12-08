//go:build linux

package lab

import (
	"context"
	"os/exec"
	"syscall"
	"time"
)

func ownedCommand(ctx context.Context, executable string, args ...string) *exec.Cmd {
	cmd := exec.CommandContext(ctx, executable, args...)
	cmd.SysProcAttr = &syscall.SysProcAttr{Pdeathsig: syscall.SIGKILL}
	cmd.Env = workerEnvironment()
	return cmd
}

func neuralCommand(ctx context.Context, executable string, args ...string) *exec.Cmd {
	cmd := ownedCommand(ctx, executable, args...)
	cmd.SysProcAttr.Pdeathsig = syscall.SIGTERM
	cmd.Cancel = func() error { return cmd.Process.Signal(syscall.SIGTERM) }
	cmd.WaitDelay = 5 * time.Second
	return cmd
}
