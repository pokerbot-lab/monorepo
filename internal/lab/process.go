package lab

import (
	"os"
	"strings"
)

func workerEnvironment() []string {
	env := os.Environ()
	allowed := env[:0]
	for _, item := range env {
		if !strings.HasPrefix(item, "POKERLAB_POSTGRES_DSN=") && !strings.HasPrefix(item, "POKERLAB_S3_") &&
			!strings.HasPrefix(item, apiReferenceEnv+"=") {
			allowed = append(allowed, item)
		}
	}
	return allowed
}
