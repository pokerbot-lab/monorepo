package traverse

import (
	"context"
	"encoding/json"
	"errors"
	"hash/crc32"
	"io"
	"net"
	"os"
	"path/filepath"
	"reflect"
	"sync/atomic"
	"testing"
	"time"

	"github.com/parquet-go/parquet-go"
	poker "github.com/pokerbot-lab/poker-core/game"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/test/bufconn"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/wire"
)

func pipe(t *testing.T, s *Server) wire.TraverserClient {
	t.Helper()
	l := bufconn.Listen(1 << 20)
	rpc := grpc.NewServer()
	wire.RegisterTraverserServer(rpc, s)
	go func() { _ = rpc.Serve(l) }()
	c, err := grpc.NewClient("passthrough:///buf", grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithContextDialer(func(ctx context.Context, _ string) (net.Conn, error) { return l.DialContext(ctx) }))
	if err != nil {
		rpc.Stop()
		t.Fatal(err)
	}
	t.Cleanup(func() {
		c.Close()
		rpc.Stop()
	})
	return wire.NewTraverserClient(c)
}

func job(t *testing.T) *wire.TraverseJob {
	t.Helper()
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	p, err := json.Marshal(rules)
	if err != nil {
		t.Fatal(err)
	}
	return &wire.TraverseJob{Shard: "strategy-0001-00000", Kind: "strategy", Iteration: 1, RulesJson: p,
		Teachers: []*wire.TraverseTeacher{{Weight: 1}},
		Roots:    []*wire.TraverseRoot{{Seed: 85, Seat: -1, ModelIds: []string{"", "", ""}}}}
}

func TestDisconnectAfterRowsRetriesWholeShard(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 8*time.Second)
	defer cancel()
	s := NewServer(nil, 1)
	client := pipe(t, s)
	j := job(t)
	var expected []cfr.Example
	wanted, err := Execute(ctx, j, nil, func(e cfr.Example) error {
		expected = append(expected, e)
		return nil
	})
	if err != nil || len(expected) == 0 {
		t.Fatalf("bad test fixture: %v", err)
	}
	dir := t.TempDir()
	path := filepath.Join(dir, j.Shard+".parquet")
	budget := &cfr.DatasetBudget{Limit: 1 << 20}
	type result struct {
		stats *wire.TraverseCounts
		err   error
	}
	done := make(chan result, 1)
	go func() {
		c, err := s.Collect(ctx, path, budget, j, nil, 1)
		done <- result{c, err}
	}()
	broken, err := client.Connect(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if err := broken.Send(&wire.TraverseEvent{Event: &wire.TraverseEvent_Ready{Ready: legacyVersion}}); err != nil {
		t.Fatal(err)
	}
	cmd, err := broken.Recv()
	if err != nil || !proto.Equal(cmd.GetJob(), j) {
		t.Fatalf("wrong shard leased: %v", err)
	}
	rows := make([]*wire.TraverseExample, sampleChunk)
	for i := range rows {
		rows[i] = &wire.TraverseExample{Observation: []byte{0xff}, Target: make([]float32, poker.ActionCount), Iteration: 1}
	}
	if err := broken.Send(&wire.TraverseEvent{Event: &wire.TraverseEvent_Examples{
		Examples: &wire.TraverseExamples{Rows: rows},
	}}); err != nil {
		t.Fatal(err)
	}
	if err := broken.CloseSend(); err != nil {
		t.Fatal(err)
	}
	if _, err := broken.Recv(); !errors.Is(err, io.EOF) {
		t.Fatalf("expected stream end without a completion: %v", err)
	}
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatal("partial attempt was published")
	}
	if err := WorkOnce(ctx, client); err != nil {
		t.Fatal(err)
	}
	res := <-done
	if res.err != nil || !proto.Equal(res.stats, wanted) {
		t.Fatalf("retry counts differ: got %v (%v), want %v", res.stats, res.err, wanted)
	}
	got, err := parquet.ReadFile[cfr.Example](path)
	if err != nil || !reflect.DeepEqual(got, expected) {
		t.Fatalf("retry did not publish just the expected examples: %d vs %d (%v)", len(got), len(expected), err)
	}
	files, err := os.ReadDir(dir)
	if err != nil || len(files) != 1 || s.Stats().Retries != 1 || s.Stats().Leases != 2 {
		t.Fatalf("invalid retry accounting: %v %+v", files, s.Stats())
	}
	st, err := os.Stat(path)
	if err != nil || st.Size() != budget.Used() {
		t.Fatal("failed attempt leaked disk quota")
	}
}

func TestWorkerInferenceUsesOnlyAPIApprovedCheckpoints(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 8*time.Second)
	defer cancel()
	m := &wire.Model{Id: "frozen", Head: "policy", Path: "/api-only/frozen.pt"}
	var received atomic.Int64
	predict := neural.PredictFunc(func(_ context.Context, actual *wire.Model, obs []byte) (neural.Vector, error) {
		if actual != m || len(obs) == 0 {
			t.Error("inference did not resolve to the API's trusted checkpoint")
		}
		received.Add(1)
		return neural.Vector{0, 1, 0, 0, 0, 0}, nil
	})
	s := NewServer(predict, 1)
	client := pipe(t, s)
	j := job(t)
	j.Models = []*wire.Model{{Id: m.Id, Head: m.Head}}
	j.Teachers[0].ModelId = m.Id
	models := map[string]*wire.Model{m.Id: m}
	done := make(chan error, 1)
	go func() {
		var seen uint64
		stats, err := s.Run(ctx, j, models, func(e cfr.Example) error { seen++; return nil })
		if err == nil && (stats.Roots != 1 || stats.Examples == 0 || stats.Examples != seen) {
			t.Errorf("invalid completed descriptor %+v", stats)
		}
		done <- err
	}()
	if err := WorkOnce(ctx, client); err != nil {
		t.Fatal(err)
	}
	if err := <-done; err != nil || received.Load() == 0 {
		t.Fatalf("no correctly proxied inference: %v", err)
	}
	if _, err := ApprovedPredictor(predict, models).Predict(ctx, &wire.Model{Id: "unapproved", Path: "/forged.pt"}, []byte{1}); err == nil {
		t.Fatal("approved predictor accepted a model outside the lease")
	}
}

func TestParallelLeaseMultiplexesAndPreservesDatasetOrder(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	const concurrent = 32
	const roots = 3 * concurrent // Exercise refills on the same lease after the initial wave.
	m := &wire.Model{Id: "teacher", Head: "policy", Path: "/api-only/weights.pt"}
	models := map[string]*wire.Model{m.Id: m}
	j := job(t)
	j.Roots = nil
	j.Models = []*wire.Model{{Id: m.Id, Head: m.Head}}
	j.Teachers[0].ModelId = m.Id
	for i := range roots {
		j.Roots = append(j.Roots, &wire.TraverseRoot{Seed: uint64(i + 70), Seat: -1, ModelIds: []string{"", "", ""}})
	}
	predict := func(_ context.Context, _ *wire.Model, obs []byte) (neural.Vector, error) {
		h := crc32.ChecksumIEEE(obs)
		return neural.Vector{float32(h%32) / 10, float32((h>>8)%32) / 10, 0, 0, 0, 2}, nil
	}
	var wanted []cfr.Example
	emit := func(e cfr.Example) error { wanted = append(wanted, e); return nil }
	expected, err := Execute(ctx, j, neural.PredictFunc(predict), emit)
	if err != nil {
		t.Fatal(err)
	}

	var pushed atomic.Int32
	allArrived := make(chan struct{})
	s := NewServer(neural.PredictFunc(func(ctx context.Context, trusted *wire.Model, obs []byte) (neural.Vector, error) {
		if trusted != m {
			return neural.Vector{}, errors.New("unknown model")
		}
		switch n := pushed.Add(1); {
		case n == concurrent:
			close(allArrived)
		case n < concurrent:
			select {
			case <-allArrived:
			case <-ctx.Done():
				return neural.Vector{}, ctx.Err()
			}
		}
		return predict(ctx, trusted, obs)
	}), concurrent)
	client := pipe(t, s)
	var got []cfr.Example
	done := make(chan error, 1)
	go func() {
		stats, err := s.Run(ctx, j, models, func(e cfr.Example) error { got = append(got, e); return nil })
		if err == nil && !proto.Equal(stats, expected) {
			err = errors.New("parallel counts differed from serial")
		}
		done <- err
	}()
	if err := WorkOnce(ctx, client); err != nil {
		t.Fatal(err)
	}
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	if s.Stats().PeakInFlight != concurrent || s.Stats().Leases != 1 || !reflect.DeepEqual(wanted, got) {
		t.Fatalf("ordering or concurrency changed: got %d rows, want %d; %+v", len(got), len(wanted), s.Stats())
	}
}

func TestLeaseHasHardLimitOnOutstandingInference(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 8*time.Second)
	defer cancel()
	m := &wire.Model{Id: "teacher", Head: "policy"}
	p := neural.PredictFunc(func(ctx context.Context, _ *wire.Model, _ []byte) (neural.Vector, error) {
		<-ctx.Done()
		return neural.Vector{}, ctx.Err()
	})
	s := NewServer(p, 1)
	client := pipe(t, s)
	j := job(t)
	done := make(chan error, 1)
	go func() {
		_, err := s.Run(ctx, j, map[string]*wire.Model{m.Id: m}, func(cfr.Example) error { return nil })
		done <- err
	}()
	stream, err := client.Connect(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if err := stream.Send(&wire.TraverseEvent{Event: &wire.TraverseEvent_Ready{Ready: Version}}); err != nil {
		t.Fatal(err)
	}
	if reply, err := stream.Recv(); err != nil || reply.GetRootWorkers() != 1 {
		t.Fatalf("bad lease: %v %v", reply, err)
	}
	for id := range uint64(2) {
		err := stream.Send(&wire.TraverseEvent{Event: &wire.TraverseEvent_Inference{
			Inference: &wire.TraverseInference{RequestId: id + 1, ModelId: m.Id, Observation: []byte{1}},
		}})
		if err != nil {
			t.Fatal(err)
		}
	}
	if err := <-done; err == nil || err.Error() != "inference exceeded lease credit or reused an active request ID" {
		t.Fatalf("excess inference was not rejected: %v", err)
	}
}

func TestSingleLeaseCollects2048InferenceRequests(t *testing.T) {
	const count = 2048
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	m := &wire.Model{Id: "batch-only-checkpoint", Head: "policy"}
	b := neural.NewBatcher(ctx, neural.Config{BatchSize: count, QueueSize: count, MaxWait: 3 * time.Second},
		func(_ context.Context, actual *wire.Model, obs [][]byte) ([]neural.Vector, error) {
			if actual != m {
				return nil, errors.New("inference did not select the pinned model")
			}
			results := make([]neural.Vector, len(obs))
			for i, row := range obs {
				results[i][0] = float32(int(row[0])<<8 | int(row[1]))
			}
			return results, nil
		})
	defer b.Close()
	s := NewServer(b, count)
	client := pipe(t, s)
	j := job(t)
	for len(j.Roots) < count {
		j.Roots = append(j.Roots, j.Roots[0])
	}
	done := make(chan error, 1)
	go func() {
		_, err := s.Run(ctx, j, map[string]*wire.Model{m.Id: m}, func(cfr.Example) error { return nil })
		done <- err
	}()
	stream, err := client.Connect(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if err := stream.Send(&wire.TraverseEvent{Event: &wire.TraverseEvent_Ready{Ready: Version}}); err != nil {
		t.Fatal(err)
	}
	if reply, err := stream.Recv(); err != nil || reply.GetRootWorkers() != count {
		t.Fatalf("bad lease: %v %v", reply, err)
	}
	for id := range uint64(count) {
		err := stream.Send(&wire.TraverseEvent{Event: &wire.TraverseEvent_Inference{
			Inference: &wire.TraverseInference{RequestId: id + 1, ModelId: m.Id, Observation: []byte{byte(id >> 8), byte(id)}},
		}})
		if err != nil {
			t.Fatal(err)
		}
	}
	seen := make([]bool, count)
	for range count {
		reply, err := stream.Recv()
		if err != nil {
			t.Fatal(err)
		}
		id, values := reply.GetRequestId(), reply.GetPrediction().GetValues()
		if id == 0 || id > count || seen[id-1] || len(values) == 0 || values[0] != float32(id-1) {
			t.Fatalf("wrong prediction: %v", reply)
		}
		seen[id-1] = true
	}
	if err := stream.Send(&wire.TraverseEvent{Event: &wire.TraverseEvent_Completed{
		Completed: &wire.TraverseCounts{Roots: count},
	}}); err != nil {
		t.Fatal(err)
	}
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	if stats := b.Stats(); stats.Batches != 1 || stats.MaxBatchSize != count || stats.LargeBatches != 1 || stats.LargeRows != count {
		t.Fatalf("did not batch all %d requests from a single stream: %+v", count, stats)
	}
}

func TestParallelRolloutsRejectWorkerWithoutCapability(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	server := NewScheduledServer(nil, 1, 2)
	client := pipe(t, server)
	j := job(t)
	j.Kind = "regret"
	done := make(chan error, 1)
	go func() {
		_, err := server.Run(ctx, j, nil, func(cfr.Example) error { return nil })
		done <- err
	}()
	stream, err := client.Connect(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if err := stream.Send(&wire.TraverseEvent{Event: &wire.TraverseEvent_Ready{Ready: parallelRootVersion}}); err != nil {
		t.Fatal(err)
	}
	if _, err := stream.Recv(); !errors.Is(err, io.EOF) {
		t.Fatalf("older worker was given a rollout lease: %v", err)
	}
	if err := <-done; err == nil || err.Error() != "parallel rollouts require a v3 traverser; update the worker" {
		t.Fatalf("unexpected negotiation error: %v", err)
	}
}

func TestLateCoverageRejectsV7BeforeLeasing(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	server := NewServer(nil, 1)
	client := pipe(t, server)
	j := job(t)
	j.Kind, j.WideRegretHands, j.LateRegretCoverage = "regret", true, true
	j.Roots[0].LateCoverageMode = int32(cfr.LateThreeMax)
	done := make(chan error, 1)
	go func() {
		_, err := server.Run(ctx, j, nil, func(cfr.Example) error { return nil })
		done <- err
	}()
	stream, err := client.Connect(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if err := stream.Send(&wire.TraverseEvent{Event: &wire.TraverseEvent_Ready{Ready: exactClockVersion}}); err != nil {
		t.Fatal(err)
	}
	if _, err := stream.Recv(); !errors.Is(err, io.EOF) {
		t.Fatalf("v7 was given a late-coverage lease: %v", err)
	}
	if err := <-done; err == nil || err.Error() != "late regret coverage requires a v8 traverser; update the worker" {
		t.Fatalf("unexpected negotiation error: %v", err)
	}
}

func TestDisconnectCancelsOutstandingParallelRolloutsAndRetries(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 8*time.Second)
	defer cancel()
	m := &wire.Model{Id: "pinned", Head: "policy"}
	started, stopped := make(chan struct{}, 3), make(chan struct{}, 3)
	predict := neural.PredictFunc(func(ctx context.Context, _ *wire.Model, obs []byte) (neural.Vector, error) {
		if len(obs) == 1 {
			started <- struct{}{}
			<-ctx.Done()
			stopped <- struct{}{}
			return neural.Vector{}, ctx.Err()
		}
		return neural.Vector{0, 1, 0, 0, 0, 0}, nil
	})
	s := NewScheduledServer(predict, 1, 2)
	client := pipe(t, s)
	j := job(t)
	j.Kind, j.Teachers = "regret", nil
	j.Models = []*wire.Model{{Id: m.Id, Head: m.Head}}
	j.Roots = nil
	for i := range 12 {
		j.Roots = append(j.Roots, &wire.TraverseRoot{Seed: uint64(i), Seat: int32(i % poker.Seats),
			ModelIds: []string{m.Id, m.Id, m.Id}})
	}
	path := filepath.Join(t.TempDir(), "regrets.parquet")
	done := make(chan error, 1)
	go func() {
		stats, err := s.Collect(ctx, path, &cfr.DatasetBudget{Limit: 1 << 20}, j, map[string]*wire.Model{m.Id: m}, 1)
		if err == nil && (stats.ParallelRollouts == 0 || stats.Examples == 0) {
			err = errors.New("retry did not actually evaluate parallel regret rollouts")
		}
		done <- err
	}()
	workerCtx, disconnect := context.WithCancel(ctx)
	defer disconnect()
	broken, err := client.Connect(workerCtx)
	if err != nil {
		t.Fatal(err)
	}
	if err := broken.Send(&wire.TraverseEvent{Event: &wire.TraverseEvent_Ready{Ready: Version}}); err != nil {
		t.Fatal(err)
	}
	if cmd, err := broken.Recv(); err != nil || cmd.GetRootWorkers() != 1 || cmd.GetRolloutWorkers() != 2 {
		t.Fatalf("bad combined credit: %v %v", cmd, err)
	}
	for id := range uint64(3) {
		err := broken.Send(&wire.TraverseEvent{Event: &wire.TraverseEvent_Inference{
			Inference: &wire.TraverseInference{RequestId: id + 1, ModelId: m.Id, Observation: []byte{1}},
		}})
		if err != nil {
			t.Fatal(err)
		}
	}
	for range 3 {
		select {
		case <-started:
		case <-ctx.Done():
			t.Fatal("combined lease credit was not available")
		}
	}
	disconnect()
	for range 3 {
		select {
		case <-stopped:
		case <-ctx.Done():
			t.Fatal("disconnected lease left pending inference")
		}
	}
	if err := WorkOnce(ctx, client); err != nil {
		t.Fatal(err)
	}
	if err := <-done; err != nil || s.Stats().Retries != 1 || s.Stats().Leases != 2 {
		t.Fatalf("lease was not recovered exactly once: %+v %v", s.Stats(), err)
	}
}
