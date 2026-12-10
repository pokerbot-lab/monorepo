package cfr

import (
	"context"

	"pokerlab/internal/poker"
)

// BatchAgent resolves many decision states in one call. The river solver uses
// it to score every opponent hand at once instead of one request per hand: the
// per-hand path pays transport cost dominated by round trips, not by compute.
type BatchAgent interface {
	InferBatch(ctx context.Context, states []poker.State) ([]Distribution, error)
}
