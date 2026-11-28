package lab

import (
	"fmt"
	"net/http"
	"strconv"
	"strings"
)

var escapeMetricLabel = strings.NewReplacer("\\", "\\\\", "\"", "\\\"", "\n", "\\n")

type metricLabel struct{ name, value string }

func metricLabels(labels ...metricLabel) string {
	var out strings.Builder
	for i, l := range labels {
		if i != 0 {
			out.WriteByte(',')
		}
		fmt.Fprintf(&out, `%s="%s"`, l.name, escapeMetricLabel.Replace(l.value))
	}
	return out.String()
}

func (m *Monitor) serveMetrics(w http.ResponseWriter, _ *http.Request) {
	live, models := m.live(), m.signals()
	var b strings.Builder
	base := metricLabels(metricLabel{"run", live.Run}, metricLabel{"arm", live.Arm}, metricLabel{"run_source", live.Source})
	put := func(name, labels string, value float64) {
		if validLoss(value) {
			fmt.Fprintf(&b, "pokerlab_%s{%s} %s\n", name, labels, strconv.FormatFloat(value, 'g', -1, 64))
		}
	}
	add := func(existing string, labels ...metricLabel) string { return existing + "," + metricLabels(labels...) }
	put("run_info", base, 1)
	put("stage_info", add(base, metricLabel{"stage", live.Stage}), 1)
	put("iteration", base, float64(live.Iteration))
	put("committed_generations", base, float64(live.Committed))
	put("traversal_nodes_per_second", base, live.NodesPerSec)
	put("inference_mean_batch", base, live.Inference.MeanBatchSize)
	put("inference_queue_p95_milliseconds", base, float64(live.Inference.QueueP95MS))
	if live.Traversal != nil {
		put("traversal_lease_retries", base, float64(live.Traversal.Retries))
	}
	for _, s := range models {
		key := add(base, metricLabel{"line", s.Line}, metricLabel{"head", s.Head})
		if s.Loss != nil {
			put("fit_loss", key, *s.Loss)
			put("fit_generation", key, float64(s.Iteration))
		}
		if s.Steps > 0 {
			put("fit_step", key, float64(s.Step))
			put("fit_step_budget", key, float64(s.Steps))
		}
		if s.PeakAllocated > 0 {
			put("fit_peak_gpu_bytes", key, float64(s.PeakAllocated))
		}
		if s.Accuracy != nil || s.Value != nil || len(s.Actions) > 0 {
			put("validation_generation", key, float64(s.ValidationIteration))
		}
		if q := s.Accuracy; q != nil {
			quality := add(key, metricLabel{"metric", q.Metric})
			put("accuracy_eligible", quality, float64(q.Eligible))
			if q.Eligible > 0 {
				put("accuracy", quality, float64(q.Correct)/float64(q.Eligible))
			}
			if q.Loss != nil {
				put("validation_loss", add(key, metricLabel{"metric", q.LossMetric}), *q.Loss)
			}
		}
		if v := s.Value; v != nil && v.Overall.Boundaries > 0 {
			q := v.Overall
			put("value_brier", key, q.ValueBrier)
			put("value_chip_baseline_brier", key, q.ChipsBrier)
			if q.WinnerTop1 != nil {
				quality := add(key, metricLabel{"metric", "winner_top1"})
				put("accuracy", quality, *q.WinnerTop1)
				put("accuracy_eligible", quality, float64(q.Boundaries))
			}
			if q.LogLoss != nil {
				put("validation_loss", add(key, metricLabel{"metric", "winner_log_loss"}), *q.LogLoss)
			}
			for _, bin := range q.ProbabilityBins {
				if bin.Seats <= 0 {
					continue
				}
				binKey := add(key, metricLabel{"bin", fmt.Sprintf("%.1f", float64(bin.Bin)/10)})
				put("value_probability_seats", binKey, float64(bin.Seats))
				put("value_probability_mean", binKey, bin.ProbabilitySum/float64(bin.Seats))
				put("value_probability_win_rate", binKey, float64(bin.Wins)/float64(bin.Seats))
			}
		}
		for _, g := range s.Actions {
			if g.Decisions == 0 || s.Head == "value" {
				continue
			}
			group := add(key, metricLabel{"format", g.Format}, metricLabel{"street", g.Street}, metricLabel{"source", g.Source})
			put("action_decisions", group, float64(g.Decisions))
			for i, name := range monitorActions {
				action := add(group, metricLabel{"action", name})
				put("action_mass", action, g.Actions[i])
				put("action_legal_opportunities", action, float64(g.Opportunities[i]))
			}
		}
	}
	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	_, _ = w.Write([]byte(b.String()))
}
