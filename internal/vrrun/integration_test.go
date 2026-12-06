package vrrun

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"pokerlab/internal/ledger"
	"pokerlab/internal/objectstore"
	"pokerlab/internal/poker"
	"pokerlab/internal/vr"
	"pokerlab/internal/vrwire"

	"google.golang.org/grpc"
)

type cutAtAck struct {
	grpc.ServerStream
	drop *atomic.Bool
	step int32
}

func (s cutAtAck) SendMsg(msg any) error {
	req := msg.(*vrwire.Request)
	if req.GetAck() == s.step && s.drop.CompareAndSwap(true, false) {
		// ACK is sent only after the actual MinIO copy and PostgreSQL write.
		return errors.New("integration: cut after durable checkpoint")
	}
	return s.ServerStream.SendMsg(msg)
}

func TestSignedWorkerRunAndExactRestart(t *testing.T) {
	dsn := os.Getenv("POKERLAB_VR_TEST_DSN")
	python := os.Getenv("POKERLAB_VR_TEST_PYTHON")
	if dsn == "" || python == "" || !objectstore.Requested() {
		t.Skip("requires private PostgreSQL/MinIO and a PyTorch interpreter; see docs/vr-selfplay.md")
	}
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Minute)
	defer cancel()
	rules, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	device := os.Getenv("POKERLAB_VR_TEST_DEVICE")
	if device == "" {
		device = "cpu"
	}
	p := Production(28442)
	p.Tournaments, p.ShardSize, p.AdvBatch, p.QBatch, p.PiBatch = 16, 100, 16, 8, 8
	p.OptimizerCheckpointEvery = 2
	p.Recipe.Iterations, p.Recipe.Episodes, p.Recipe.ProtectedStarts = 5, 120, 6
	p.Recipe.QCapacity, p.Recipe.PiCapacity = 1024, 1024
	small := vr.HeadBudget{Steps: 4, Width: 32, Blocks: 1, FFN: 64, MinParameters: 1, MaxParameters: 100000}
	p.Recipe.R, p.Recipe.Instant, p.Recipe.Q, p.Recipe.Pi = small, small, small, small
	rt := Runtime{Workers: 32, InferenceBatch: 32, Scratch: t.TempDir()}
	bucket := "pokerlab-vr-integration"
	runID := fmt.Sprintf("vr-it-%d", time.Now().UnixNano())
	one := func(id string, interrupt bool, plan Plan, checkBoundary ...func(store, *Broker, Generation) []Generation) []Generation {
		t.Helper()
		rt := rt
		if plan.MicroBatch == 0 {
			rt.Config = filepath.Join(rt.Scratch, id+".json")
			if err := os.WriteFile(rt.Config, []byte(`{"Version":1}`), 0600); err != nil {
				t.Fatal(err)
			}
		}
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		defer ln.Close()
		var drop atomic.Bool
		drop.Store(interrupt)
		srv := grpc.NewServer(grpc.StreamInterceptor(func(a any, stream grpc.ServerStream, _ *grpc.StreamServerInfo, handler grpc.StreamHandler) error {
			return handler(a, cutAtAck{stream, &drop, int32(plan.OptimizerCheckpointEvery)})
		}))
		defer srv.Stop()
		b := NewBroker()
		vrwire.RegisterWorkerServer(srv, b)
		go func() { _ = srv.Serve(ln) }()
		archives := make(chan error, 1)
		legacyInterrupt := interrupt && !plan.OnePass
		if legacyInterrupt {
			ready := make(chan struct{})
			go func() {
				archives <- ledger.WithVRArchiveNotifications(ctx, dsn, func(next func(context.Context) (string, error)) error {
					close(ready)
					for {
						name, err := next(ctx)
						if err != nil || name == id {
							return err
						}
					}
				})
			}()
			select {
			case <-ready:
			case err := <-archives:
				t.Fatal(err)
			case <-ctx.Done():
				t.Fatal(ctx.Err())
			}
		}
		spawn := func(addr string, extra ...string) <-chan error {
			args := append([]string{"-m", "neural_agent.vr.worker", "--api", addr, "--device", device}, extra...)
			cmd := exec.CommandContext(ctx, python, args...)
			cmd.Dir = "../.."
			for _, e := range os.Environ() {
				if !strings.HasPrefix(e, "POKERLAB_") {
					cmd.Env = append(cmd.Env, e)
				}
			}
			cmd.Env = append(cmd.Env, "PYTHONDONTWRITEBYTECODE=1")
			cmd.Stderr = os.Stderr
			done := make(chan error, 1)
			if err := cmd.Start(); err != nil {
				t.Fatal(err)
			}
			go func() { done <- cmd.Wait() }()
			return done
		}
		finished := spawn(ln.Addr().String())
		result := make(chan error, 1)
		go func() {
			result <- run(ctx, b, dsn, bucket, id, false, rules, plan, rt)
		}()
		if interrupt {
			select {
			case <-finished:
				if drop.Load() {
					t.Fatal("VR worker exited before the checkpoint was committed")
				}
			case err := <-result:
				t.Fatalf("run stopped before reconnect: %v", err)
			case <-ctx.Done():
				t.Fatal(ctx.Err())
			}
			if legacyInterrupt {
				// A revision proposed during an interrupted fit must affect only
				// the next iteration, including after a worker reconnect.
				if err := os.WriteFile(rt.Config, []byte(`{"Version":2,"LearningRate":0.0004}`), 0600); err != nil {
					t.Fatal(err)
				}
			}
			finished = spawn(ln.Addr().String())
		}
		select {
		case err := <-result:
			if err != nil {
				t.Fatal(err)
			}
		case err := <-finished:
			t.Fatalf("replacement worker exited: %v", err)
		case <-ctx.Done():
			t.Fatal(ctx.Err())
		}
		// A second invocation observes the immutable final generation and
		// doesn't submit work or make any new task attempts.
		if err := run(ctx, b, dsn, bucket, id, true, rules, plan, rt); err != nil {
			t.Fatal(err)
		}
		db, err := ledger.Open(ctx, dsn)
		if err != nil {
			t.Fatal(err)
		}
		defer db.Close()
		if err := db.Own(ctx, id); err != nil {
			t.Fatal(err)
		}
		rows, err := db.Generations(ctx)
		if err != nil || len(rows) != plan.Recipe.Iterations {
			t.Fatalf("committed generations: %d / %v", len(rows), err)
		}
		out := make([]Generation, len(rows))
		for i, data := range rows {
			if err := json.Unmarshal(data, &out[i]); err != nil || out[i].Iteration != i+1 {
				t.Fatalf("bad published generation %d: %v", i+1, err)
			}
		}
		selected := out[max(0, len(out)-2)]
		for _, check := range checkBoundary {
			objects, err := objectstore.Open(ctx, id, bucket, false)
			if err != nil {
				t.Fatal(err)
			}
			probe := check(store{db, objects, rt.Scratch}, b, out[len(out)-1])
			if len(probe) > 0 {
				if err := db.SetState(ctx, "running", ""); err != nil {
					t.Fatal(err)
				}
				all := append([]Generation(nil), out...)
				for _, g := range probe {
					raw, err := json.Marshal(g)
					if err != nil {
						t.Fatal(err)
					}
					if err := db.Publish(ctx, g.Iteration, raw); err != nil {
						t.Fatal(err)
					}
					all = append(all, g)
					if err := (store{db, objects, rt.Scratch}).retain(ctx, all, all[len(all)-1].Iteration); err != nil {
						t.Fatal(err)
					}
				}
				selected = probe[len(probe)-1]
			}
		}
		if plan.ManualPi {
			for _, g := range out {
				if len(g.Weights) != 3 || g.Policy != nil || g.Fits["Pi"] != nil || g.PiSeen < 1 {
					t.Fatalf("main loop fitted a policy or stopped collecting replay: %+v", g)
				}
			}
			// The training ownership lock is still held by db; publishing
			// a manual policy must use a different task scope.
			la, err := net.Listen("tcp", "127.0.0.1:0")
			if err != nil {
				t.Fatal(err)
			}
			defer la.Close()
			server := grpc.NewServer()
			defer server.Stop()
			publisher := NewBroker()
			vrwire.RegisterWorkerServer(server, publisher)
			go func() { _ = server.Serve(la) }()
			spawn(la.Addr().String())
			pub, err := TrainPolicy(ctx, publisher, dsn, bucket, id, selected.Iteration, rt.Scratch)
			replayOK := pub.ReplaySHA == selected.Buffers.Digest
			if selected.PiReplay != nil {
				replayOK = shaRE.MatchString(pub.ReplaySHA) && pub.ReplaySHA != selected.Buffers.Digest
			}
			if err != nil || pub.Snapshot.Iteration != selected.Iteration || !replayOK ||
				pub.Snapshot.SHA256 != pub.Artifact.Digest || !shaRE.MatchString(pub.Snapshot.SHA256) {
				t.Fatalf("manual Π publication: %+v, %v", pub, err)
			}
			// No attached worker is required to fetch the same sealed release.
			again, err := TrainPolicy(ctx, NewBroker(), dsn, bucket, id, selected.Iteration, rt.Scratch)
			if err != nil || again != pub {
				t.Fatalf("manual publication was not idempotent: %+v, %v", again, err)
			}
			archives, err := ledger.ReadVRArchives(ctx, dsn, id, vr.Protocol)
			if err != nil || len(archives) != 1 || archives[0].SHA256 != pub.Snapshot.SHA256 {
				t.Fatalf("manual archive is not indexed: %+v, %v", archives, err)
			}
			_, model, _, err := snapshot(ctx, dsn, bucket, pub.Snapshot, false)
			if err != nil || model.archive.GetSha256() != pub.Snapshot.SHA256 {
				t.Fatalf("manual archive is not readable by the arena: %v", err)
			}
		}
		if legacyInterrupt {
			select {
			case err := <-archives:
				if err != nil {
					t.Fatal(err)
				}
			case <-ctx.Done():
				t.Fatal(ctx.Err())
			}
			la, err := net.Listen("tcp", "127.0.0.1:0")
			if err != nil {
				t.Fatal(err)
			}
			defer la.Close()
			server := grpc.NewServer()
			defer server.Stop()
			a := NewAuditBroker()
			vrwire.RegisterWorkerServer(server, a)
			go func() { _ = server.Serve(la) }()
			spawn(la.Addr().String(), "--audit-only")
			snapshot := SnapshotID{Run: id, Iteration: 1, SHA256: out[0].Policy.Digest}
			result, err := Audit(ctx, a, dsn, bucket, snapshot, snapshot, 410291, 8, 8)
			if err != nil {
				t.Fatal(err)
			}
			for _, row := range result.Formats {
				if row.Wins != 8 {
					t.Fatalf("same archived policy must win once per block: %+v", row)
				}
			}
			retained := out[len(out)-2]
			candidate := SnapshotID{Run: id, Iteration: retained.Iteration, SHA256: retained.Weights["Pi"].Digest}
			live, err := AuditLive(ctx, a, dsn, bucket, candidate, snapshot, 410291, 8, 8)
			if err != nil || live.Candidate != candidate || len(live.Formats) != 3 {
				t.Fatalf("retained Π audit: %+v, %v", live, err)
			}
			for _, tournament := range []bool{false, true} {
				test, err := AuditHeads(ctx, a, dsn, bucket, HeadAuditOptions{Run: id, Iteration: retained.Iteration,
					Reference: snapshot, Seed: 410291, Blocks: 8, Workers: 8, Tournament: tournament})
				if err != nil || test.CumulativeSHA != retained.Weights["R"].Digest ||
					test.InstantSHA != retained.Weights["r"].Digest || test.PolicyIteration != retained.Iteration+1 ||
					test.Reference != snapshot || len(test.Formats) != 3 {
					t.Fatalf("signed R/r audit: %+v, %v", test, err)
				}
				for _, score := range test.Formats {
					if math.Abs(score.Difference.Mean-(score.Predictive.Mean-score.ROnly.Mean)) > 1e-10 {
						t.Fatalf("incorrect paired difference: %+v", score)
					}
				}
			}
		}
		return out
	}
	got := one(runID, true, p)
	if got[0].Fits["R"].Resumed != 2 || got[0].Fits["r"].Resumed != 0 {
		t.Fatal("restart did not resume exactly the interrupted head and acknowledged step")
	}
	if got[0].Config.Version != 1 || got[1].Config.Version != 2 ||
		got[0].Config.LearningRate != .0003 || got[1].Config.LearningRate != .0004 || got[1].PlanSHA == got[0].PlanSHA {
		t.Fatal("revision did not take effect at the next committed boundary")
	}
	p.Recipe.Iterations = 1
	ref := one(runID+"-reference", false, p)
	// No step or tensor changed. torch.save of these role weights serializes
	// the same bytes independent of the fit checkpoint path.
	for _, role := range roles {
		if got[0].Weights[role].Digest != ref[0].Weights[role].Digest {
			t.Errorf("%s learned different weights after restart", role)
		}
	}
	// Exercise the actual 2048-row protocol through signed artifact I/O
	// without running the long production budget in an integration test.
	logical := p
	logical.Version = 2
	logical.Tournaments, logical.ShardSize = 96, 500
	logical.Recipe.Episodes, logical.Recipe.ProtectedStarts = 3000, 150
	logical.Recipe.QCapacity, logical.Recipe.PiCapacity = 16384, 16384
	logical.AdvBatch, logical.QBatch, logical.PiBatch, logical.MicroBatch = 2048, 2048, 2048, 64
	logicalResult := one(runID+"-logical", false, logical)[0]
	for _, role := range roles {
		fit := logicalResult.Fits[role]
		if fit.Batch != 2048 || fit.Microbatch != 64 || fit.Steps != 4 || fit.Sampled != 4*2048 {
			t.Errorf("%s did not use 2048 rows per optimizer step: %+v", role, fit)
		}
	}
	manual := p
	manual.Version, manual.ManualPi = 4, true
	manual.Recipe.Iterations = 5
	manual.AdvBatch, manual.QBatch, manual.PiBatch, manual.MicroBatch = 16, 8, 8, 4
	one(runID+"-manual", false, manual)
	refFit := manual
	refFit.Version, refFit.ReferenceFit, refFit.LearningRate = 5, true, .001
	refFit.Recipe.Iterations, refFit.Recipe.Q.Steps = 2, 50
	refFit.Recipe.Instant = ReferenceProduction(refFit.Seed).Recipe.Instant
	refFit.Recipe.Instant.Steps = small.Steps
	refFit.Recipe.PiCapacity = 32 // An already sampled historical layer at migration.
	refRows := one(runID+"-reference-fit", false, refFit, func(s store, b *Broker, prev Generation) []Generation {
		// Use a short fixture fit, but the actual old and new r architectures.
		// Successful collection and Q fitting require loading both signed
		// r artifacts with the architecture of their respective generation.
		p := prev.Config
		p.Version = compactVersion
		p.Recipe.Instant = compactInstant(p.Recipe.Instant)
		hash, err := descriptor(rules, p)
		if err != nil {
			t.Fatal(err)
		}
		g, err := s.iteration(ctx, b, rules, p, hash, rt, prev.Iteration+1, prev)
		if err != nil {
			t.Fatalf("transition to compact r: %v", err)
		}
		if g.Fits["r"].Parameters != 461089 || g.Fits["r"].AdamSteps != int32(small.Steps) ||
			prev.Fits["r"].Parameters != 1141249 || g.Fits["Q"].TargetSyncs != 1 {
			t.Fatalf("wrong receipts crossing the compact r boundary: %+v", g.Fits)
		}
		out := []Generation{g}
		old := g
		p.Version, p.PartitionedPi, p.Recipe.PiCapacity = expandedVersion, true, 96
		hash, err = descriptor(rules, p)
		if err != nil {
			t.Fatal(err)
		}
		for i := range 7 {
			switch i {
			case 2:
				p.Version, p.Recipe.Instant.Steps = longInstantVersion, 2*p.Recipe.R.Steps
			case 3:
				p.Version, p.Recipe.Instant.Steps = extendedInstantVersion, 3*p.Recipe.R.Steps
			case 4:
				// The longer cumulative fit ends between acknowledged
				// optimizer checkpoints, like steps=975, interval=250.
				p.Version, p.Recipe.R.Steps, p.Recipe.Instant.Steps = largerAdvantageVersion, small.Steps+1, 24
			case 5:
				p.Version, p.Recipe.Q.Steps = longCriticVersion, 60
			case 6:
				p.Version, p.Recipe.R.Steps, p.Recipe.Instant.Steps, p.Recipe.Q.Steps = scaledTrainingVersion, 7, 31, 78
				p.OptimizerCheckpointEvery = 4 // All three heads finish after the last interval.
			}
			hash, err = descriptor(rules, p)
			if err != nil {
				t.Fatal(err)
			}
			prior := g.Fits["R"].AdamSteps
			g, err = s.iteration(ctx, b, rules, p, hash, rt, g.Iteration+1, g)
			if err != nil {
				t.Fatalf("expand replay: %v", err)
			}
			if g.PiReplay.History != old.Buffers || g.PiReplay.HistorySeen != old.PiSeen ||
				g.PiReplay.historyRows() != 32 || g.PiReplay.rows(g.PiSeen, p.Recipe.PiCapacity) != 96 {
				t.Fatalf("bad partitioned Π receipt: %+v", g.PiReplay)
			}
			if p.Version >= longInstantVersion {
				R, instant := g.Fits["R"], g.Fits["r"]
				if R.Steps != int32(p.Recipe.R.Steps) || R.AdamSteps != prior+R.Steps ||
					instant.Steps != int32(p.Recipe.Instant.Steps) || instant.AdamSteps != instant.Steps ||
					instant.AdvantagePrefixSha256 != R.SelectionSha256 || instant.SelectionSha256 == R.SelectionSha256 {
					t.Fatalf("long r fit did not consume the shared prefix then additional batches: %+v", instant)
				}
			}
			if p.Version >= longCriticVersion {
				q := g.Fits["Q"]
				if q.Steps != int32(p.Recipe.Q.Steps) || q.AdamSteps != q.Steps || q.TargetSyncs != q.Steps/qTargetPeriod {
					t.Fatalf("long Q fit used the wrong optimizer or target cadence: %+v", q)
				}
			}
			out = append(out, g)
		}
		return out
	})
	for i, g := range refRows {
		if g.Fits["R"].AdamSteps != int32((i+1)*small.Steps) ||
			g.Fits["r"].AdamSteps != int32(small.Steps) ||
			g.Fits["Q"].AdamSteps != 50 || g.Fits["Q"].TargetSyncs != 1 {
			t.Fatalf("wrong reference fit receipts at iteration %d: %+v", i+1, g.Fits)
		}
	}
	adaptive := OnePassProduction(p.Seed)
	adaptive.Recipe.R, adaptive.Recipe.Instant, adaptive.Recipe.Q, adaptive.Recipe.Pi = small, small, small, small
	adaptive.Recipe.R.Steps, adaptive.Recipe.Instant.Steps, adaptive.Recipe.Q.Steps, adaptive.Recipe.Pi.Steps = 7, 3, 5, 6
	adaptive.Recipe.Iterations, adaptive.Recipe.Episodes, adaptive.Recipe.ProtectedStarts = 4, 120, 6
	adaptive.Recipe.QCapacity, adaptive.Recipe.PiCapacity, adaptive.AdvantageCapacity = 399, 37, 311
	adaptive.Tournaments, adaptive.ShardSize = 16, 100
	adaptive.AdvBatch, adaptive.QBatch, adaptive.PiBatch, adaptive.MicroBatch = 64, 64, 64, 64
	adaptive.OptimizerCheckpointEvery = 2
	var lastAdam = map[string]int64{}
	var advantageSeen int64
	for _, g := range one(runID+"-one-pass", false, adaptive) {
		var fresh int64
		for _, shard := range g.Shards {
			fresh += int64(shard.Receipt.Advantage)
		}
		advantageSeen += fresh
		if g.AdvantageSeen != advantageSeen || g.Policy != nil || g.Fits["Pi"] != nil {
			t.Fatalf("bad one-pass buffers or automatic Π: iteration %d", g.Iteration)
		}
		for _, role := range []string{"R", "r", "Q"} {
			seen, stored := fresh, fresh
			switch role {
			case "R":
				stored = min(advantageSeen, int64(adaptive.AdvantageCapacity))
				seen = stored
			case "Q":
				seen = g.QSeen
				stored = min(seen, int64(adaptive.Recipe.QCapacity))
			}
			result := g.Fits[role]
			err := checkOnePassFit(result, budget(adaptive.Recipe, role), 64, stored, stored, seen, lastAdam[role], role == "Q")
			if err != nil {
				t.Fatalf("bad adaptive receipt for %s at %d: %+v", role, g.Iteration, result)
			}
			lastAdam[role] = int64(result.AdamSteps)
		}
	}
	epoch := FreshEpochProduction(p.Seed)
	epoch.Recipe.R, epoch.Recipe.Instant, epoch.Recipe.Q, epoch.Recipe.Pi = small, small, small, small
	epoch.Recipe.R.Steps, epoch.Recipe.Instant.Steps = 64, 24
	epoch.Recipe.Iterations, epoch.Recipe.Episodes, epoch.Recipe.ProtectedStarts = 3, 120, 6
	epoch.Recipe.QCapacity, epoch.Recipe.PiCapacity = 399, 37
	epoch.Tournaments, epoch.ShardSize = 16, 100
	epoch.AdvBatch, epoch.QBatch, epoch.PiBatch, epoch.MicroBatch = 128, 128, 128, 128
	epoch.OptimizerCheckpointEvery = 3
	epochs := one(runID+"-epochs", true, epoch)
	clear(lastAdam)
	for _, g := range epochs {
		var fresh int64
		for _, shard := range g.Shards {
			fresh += int64(shard.Receipt.Advantage)
		}
		if g.AdvantageSeen != 0 || !g.Config.OnePass || g.Config.AdvantageCapacity != 0 {
			t.Fatalf("epoch profile retained an advantage FIFO: generation %d", g.Iteration)
		}
		if err := checkSharedAdvantageEpochs(&g); err != nil {
			t.Fatal(err)
		}
		for _, role := range []string{"R", "r", "Q"} {
			stored, seen := fresh, fresh
			if role == "Q" {
				seen = g.QSeen
				stored = min(seen, int64(epoch.Recipe.QCapacity))
			}
			result := g.Fits[role]
			err := checkAdaptiveFit(result, budget(epoch.Recipe, role), 128, stored, stored, seen,
				lastAdam[role], epoch.AdvantageEpochs.forRole(role), role == "Q")
			if err != nil {
				t.Fatalf("bad epoch fit receipt for %s at %d: %+v", role, g.Iteration, result)
			}
			lastAdam[role] = int64(result.AdamSteps)
			if role != "Q" {
				if err := validateHeadAuditFit(&g, role); err != nil {
					t.Fatal(err)
				}
			}
		}
	}
	first := epochs[0].Fits["R"]
	if first.Resumed != 3 || first.Steps/8 != 2 || epochs[0].Fits["r"].Resumed != 0 {
		t.Fatalf("expected a precise restart inside the second R epoch: %+v", first)
	}
	objects, err := objectstore.Open(ctx, runID, bucket, false)
	if err != nil {
		t.Fatal(err)
	}
	check := func(a ledger.Artifact, live bool) {
		t.Helper()
		if err := objects.StreamVerified(ctx, a, io.Discard); (err == nil) != live {
			t.Fatalf("retention of %s: wanted live=%v, got %v", a.Name, live, err)
		}
	}
	for i, g := range got {
		check(g.Schedule, i >= 3)
		check(g.Shards[0].Artifact, i >= 3)
		check(g.Buffers, i >= 2)
		check(g.Weights["Q"], i == 0 || i >= 2)
		if (g.Policy != nil) != (i == 0 || i == 4) {
			t.Fatalf("unexpected archive for iteration %d", i+1)
		}
		if g.Policy != nil {
			check(*g.Policy, true)
		}
	}
}
