package traverse

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log"
	"sync"
	"time"

	"pokerlab/internal/cfr"
	"pokerlab/internal/wire"
	"pokerlab/internal/workertls"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

// Worker uses independent leases over one HTTP/2 connection. An abrupt
// disconnect loses only its in-flight shards, not controller state.
func Worker(ctx context.Context, addr string, slots int, tls workertls.Files) error {
	if slots < 1 || slots > 1024 {
		return fmt.Errorf("traverser requires 1–1024 slots")
	}
	creds, err := tls.ClientCredentials(addr)
	if err != nil {
		return err
	}
	conn, err := grpc.NewClient("passthrough:///"+addr, grpc.WithTransportCredentials(creds), grpc.WithNoProxy(),
		grpc.WithDefaultCallOptions(grpc.MaxCallRecvMsgSize(MessageLimit), grpc.MaxCallSendMsgSize(MessageLimit)))
	if err != nil {
		return err
	}
	defer conn.Close()
	client := wire.NewTraverserClient(conn)
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	var wg sync.WaitGroup
	for i := range slots {
		wg.Go(func() {
			for ctx.Err() == nil {
				if err := WorkOnce(ctx, client); err == nil {
					continue
				} else if ctx.Err() != nil {
					return
				} else if status.Code(err) == codes.PermissionDenied || status.Code(err) == codes.Unauthenticated {
					cancel(err)
					return
				} else if i == 0 {
					log.Printf("traverser reconnecting: %v", err)
				}
				timer := time.NewTimer(250 * time.Millisecond)
				select {
				case <-ctx.Done():
					timer.Stop()
					return
				case <-timer.C:
				}
			}
		})
	}
	wg.Wait()
	if cause := context.Cause(ctx); status.Code(cause) == codes.PermissionDenied || status.Code(cause) == codes.Unauthenticated {
		return cause
	}
	return nil
}

func WorkOnce(ctx context.Context, client wire.TraverserClient) error {
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	stream, err := client.Connect(ctx)
	if err != nil {
		return err
	}
	if err := stream.Send(&wire.TraverseEvent{Event: &wire.TraverseEvent_Ready{Ready: Version}}); err != nil {
		return err
	}
	cmd, err := stream.Recv()
	if err != nil {
		return err
	}
	job := cmd.GetJob()
	if job == nil || cmd.GetRootWorkers() < 1 || cmd.GetRootWorkers() > MaxRootWorkers {
		return fmt.Errorf("expected a leased shard")
	}
	proxy := newInferenceStream(ctx, cancel, stream)
	send := proxy.send
	rows := make([]*wire.TraverseExample, 0, sampleChunk)
	flush := func() error {
		if len(rows) == 0 {
			return nil
		}
		err := send(&wire.TraverseEvent{Event: &wire.TraverseEvent_Examples{
			Examples: &wire.TraverseExamples{Rows: rows},
		}})
		clear(rows)
		rows = rows[:0]
		return err
	}
	counts, workErr := ExecuteScheduled(ctx, job, proxy, int(cmd.GetRootWorkers()), int(cmd.GetRolloutWorkers()), int(cmd.GetBankedTreeWorkers()), func(e cfr.Example) error {
		rows = append(rows, &wire.TraverseExample{Observation: e.Observation, Target: e.Target, Iteration: e.Iteration})
		if len(rows) == cap(rows) {
			return flush()
		}
		return nil
	})
	if workErr == nil {
		if err := flush(); err != nil {
			return err
		}
		err = send(&wire.TraverseEvent{Event: &wire.TraverseEvent_Completed{Completed: counts}})
	} else {
		err = send(&wire.TraverseEvent{Event: &wire.TraverseEvent_Error{Error: workErr.Error()}})
	}
	if err != nil {
		return err
	}
	if err := stream.CloseSend(); err != nil {
		return err
	}
	// Wait for EOF; cancelling immediately after Send can drop completion.
	if err := <-proxy.done; !errors.Is(err, io.EOF) {
		return err
	}
	return workErr
}
