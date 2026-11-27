package neural

import (
	"testing"

	"pokerlab/internal/wire"
)

func TestOpeningQuotaRequiresWorkerCapability(t *testing.T) {
	h := NewHub()
	h.worker = &session{}
	req := &wire.Request{Job: &wire.Request_Training{Training: &wire.Training{AdvantageOpeningQuota: 8}}}
	_, err := h.request(t.Context(), req, nil, nil)
	if err == nil || err.Error() != "neural worker does not support Advantage opening quotas; update the worker" {
		t.Fatalf("unnegotiated sampling would change the training plan: %v", err)
	}
}

func TestReplayCapRequiresWorkerCapability(t *testing.T) {
	h := NewHub()
	h.worker = &session{}
	req := &wire.Request{Job: &wire.Request_Training{Training: &wire.Training{
		AdvantageReplayCap: &wire.AdvantageReplayCap{Iteration: 3, CurrentRows: 100, MaxRows: 60},
	}}}
	_, err := h.request(t.Context(), req, nil, nil)
	if err == nil || err.Error() != "neural worker does not support an Advantage replay cap; update the worker" {
		t.Fatalf("unchanged legacy worker could silently run the wrong experiment: %v", err)
	}
}

func TestPolicyLearningRateRequiresWorkerCapability(t *testing.T) {
	h := NewHub()
	h.worker = &session{}
	req := &wire.Request{Job: &wire.Request_Training{Training: &wire.Training{
		Head: "policy", PolicyLearningRate: 0.0001,
	}}}
	_, err := h.request(t.Context(), req, nil, nil)
	if err == nil || err.Error() != "neural worker does not support Policy learning-rate overrides; update the worker" {
		t.Fatalf("legacy worker could silently run the default LR: %v", err)
	}
}
