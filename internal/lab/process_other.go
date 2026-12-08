//go:build !linux

package lab

import (
	"context"
	"os/exec"
)

func ownedCommand(ctx context.Context, executable string, args ...string) *exec.Cmd {
	cmd := exec.CommandContext(ctx, executable, args...)
	cmd.Env = workerEnvironment()
	return cmd
}

func neuralCommand(ctx context.Context, executable string, args ...string) *exec.Cmd {
	return ownedCommand(ctx, executable, args...)
}
