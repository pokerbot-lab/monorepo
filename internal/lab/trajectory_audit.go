package lab

import (
	"context"
	"math"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
)

var trajectorySpots = [...]string{"all", "3max_preflop", "3max_postflop", "hu_preflop", "hu_postflop",
	"opening", "3max_facing_bet_preflop", "facing_bet"}

type TrajectoryAudit struct {
	Method       string           `json:"method"`
	TeacherCount int              `json:"teacher_snapshots"`
	Lineups      []TrajectoryPair `json:"lineups"`
}

type TrajectoryPair struct {
	Score cfr.Score        `json:"student_vs_teacher"`
	Spots []TrajectorySpot `json:"spots"`
}

type TrajectorySpot struct {
	Spot             string        `json:"spot"`
	TeacherVisits    *TraceQuality `json:"teacher_visits,omitempty"`
	StudentVisits    *TraceQuality `json:"student_visits,omitempty"`
	KLDifferenceCI95 *[2]float64   `json:"student_visits_minus_teacher_visits_kl_ci95,omitempty"`
}

type TraceQuality struct {
	Decisions      int     `json:"decisions"`
	Unsupported    int     `json:"unsupported"`
	TeacherEntropy float64 `json:"teacher_entropy"`
	StudentKL      float64 `json:"teacher_to_student_kl"`
	ControlKL      float64 `json:"teacher_to_control_kl"`
	StudentTV      float64 `json:"teacher_to_student_tv"`
	TeacherFold    float64 `json:"teacher_fold_probability"`
	StudentFold    float64 `json:"student_fold_probability"`
	ControlFold    float64 `json:"control_fold_probability"`
	TeacherRaise   float64 `json:"teacher_raise_probability"`
	StudentRaise   float64 `json:"student_raise_probability"`
	ControlRaise   float64 `json:"control_raise_probability"`
}

type traceTotals struct {
	n, unsupported int
	loss           policyLoss
	controlCE      float64
	fold, raise    [3]float64 // teacher, student, control
}

type traceBlock [2][len(trajectorySpots)]traceTotals

func (b *traceBlock) record(driver cfr.TraceDriver, d cfr.TraceDecision) {
	add := func(group int) {
		r := &b[driver][group]
		if !d.Supported {
			r.unsupported++
			return
		}
		r.n++
		r.loss.add(policyDecisionLoss(d.Teacher, d.Student, d.Legal))
		r.controlCE += policyDecisionLoss(d.Teacher, d.Control, d.Legal).ce
		for j, p := range [3]cfr.Distribution{d.Teacher, d.Student, d.Control} {
			r.fold[j] += p[0]
			r.raise[j] += p[2] + p[3] + p[4] + p[5]
		}
	}
	add(0)
	stage := 1
	if d.Players == 2 {
		stage += 2
	}
	if d.Street > 0 {
		stage++
	}
	add(stage)
	if d.Opening {
		add(5)
	}
	if d.FacingBet {
		if d.Players == 3 && d.Street == 0 {
			add(6)
		}
		add(7)
	}
}

func summarizeTrace(blocks []traceBlock, driver cfr.TraceDriver, group int) *TraceQuality {
	var s traceTotals
	for _, b := range blocks {
		x := b[driver][group]
		s.n += x.n
		s.unsupported += x.unsupported
		s.loss.add(x.loss)
		s.controlCE += x.controlCE
		for i := range s.fold {
			s.fold[i] += x.fold[i]
			s.raise[i] += x.raise[i]
		}
	}
	if s.n == 0 && s.unsupported == 0 {
		return nil
	}
	n := float64(max(s.n, 1))
	return &TraceQuality{Decisions: s.n, Unsupported: s.unsupported, TeacherEntropy: s.loss.entropy / n,
		StudentKL: max(0, (s.loss.ce-s.loss.entropy)/n), ControlKL: max(0, (s.controlCE-s.loss.entropy)/n),
		StudentTV: s.loss.tv / n, TeacherFold: s.fold[0] / n, StudentFold: s.fold[1] / n, ControlFold: s.fold[2] / n,
		TeacherRaise: s.raise[0] / n, StudentRaise: s.raise[1] / n, ControlRaise: s.raise[2] / n}
}

func traceKLInterval(blocks []traceBlock, group int, teacher, student *TraceQuality) *[2]float64 {
	if len(blocks) < 2 || teacher == nil || student == nil || teacher.Decisions == 0 || student.Decisions == 0 {
		return nil
	}
	var sumSquares float64
	var seen [2]int
	residual := func(x traceTotals, q *TraceQuality) float64 {
		return (x.loss.ce - x.loss.entropy - q.StudentKL*float64(x.n)) / float64(q.Decisions)
	}
	for _, b := range blocks {
		t, s := b[cfr.TeacherTrace][group], b[cfr.StudentTrace][group]
		if t.n > 0 {
			seen[0]++
		}
		if s.n > 0 {
			seen[1]++
		}
		d := residual(s, student) - residual(t, teacher)
		sumSquares += d * d
	}
	if seen[0] < 2 || seen[1] < 2 {
		return nil
	}
	// One cluster is one paired deal block (both drivers and all seats).
	n := float64(len(blocks))
	half := 1.96 * math.Sqrt(sumSquares*n/(n-1))
	delta := student.StudentKL - teacher.StudentKL
	return &[2]float64{delta - half, delta + half}
}

func auditTrajectoryPair(ctx context.Context, rules poker.Rules, seed uint64, roots, workers int,
	snapshots []cfr.Snapshot, student, control cfr.Agent, lineup cfr.Lineup,
) (TrajectoryPair, error) {
	blocks := make([]traceBlock, roots)
	score, err := cfr.VisitPairedTraces(ctx, rules, seed, roots, workers, snapshots, student, control, lineup,
		func(root int, driver cfr.TraceDriver, d cfr.TraceDecision) { blocks[root].record(driver, d) })
	if err != nil {
		return TrajectoryPair{}, err
	}
	report := TrajectoryPair{Score: score}
	for i, spot := range trajectorySpots {
		t, s := summarizeTrace(blocks, cfr.TeacherTrace, i), summarizeTrace(blocks, cfr.StudentTrace, i)
		if t != nil || s != nil {
			report.Spots = append(report.Spots, TrajectorySpot{Spot: spot, TeacherVisits: t, StudentVisits: s,
				KLDifferenceCI95: traceKLInterval(blocks, i, t, s)})
		}
	}
	return report, nil
}
