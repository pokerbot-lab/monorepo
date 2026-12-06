package vr

import (
	"context"
	"crypto/sha256"
	"fmt"
	"io"
	"math"

	"pokerlab/internal/poker"
	"pokerlab/internal/wire"

	"github.com/parquet-go/parquet-go"
	"github.com/parquet-go/parquet-go/compress/zstd"
	"google.golang.org/protobuf/proto"
)

const ShardProtocol = "pokerlab-vr-hand-rows-v1"
const LeagueShardProtocol = "pokerlab-vr-league-hand-rows-v1"

// Each episode starts with a marker (Step=-1), including hands that settle
// without a decision. A decision row joins the supervised actor target to a
// TD transition. The Q view and next actor's policy view never share inputs.
type HandRow struct {
	Iteration int32     `parquet:"iteration"`
	Episode   int64     `parquet:"episode"`
	Step      int32     `parquet:"step"`
	Hand      int32     `parquet:"hand"`
	Active    int32     `parquet:"active"`
	Source    int32     `parquet:"source"`
	Requested int32     `parquet:"requested_source"`
	Traverser int32     `parquet:"traverser"`
	Aborted   bool      `parquet:"aborted"`
	Payoff    []float64 `parquet:"payoff,list"`

	Observation []byte    `parquet:"observation"`
	Target      []float64 `parquet:"target,list"`
	Relative    int32     `parquet:"relative_actor"`
	QView       []byte    `parquet:"q_view"`
	Chosen      int32     `parquet:"chosen"`
	Done        bool      `parquet:"done"`
	Reward      float64   `parquet:"reward"`
	NextQ       []byte    `parquet:"next_q_view"`
	NextActor   []byte    `parquet:"next_actor_view"`
	NextRel     int32     `parquet:"next_relative_actor"`
}

type leagueHandRow struct {
	HandRow
	Lineup int32 `parquet:"lineup"`
}

type ShardReceipt struct {
	Protocol         string `json:"protocol"`
	SHA256           string `json:"sha256"`
	Bytes            int64  `json:"bytes"`
	First            int    `json:"first"`
	Episodes         int    `json:"episodes"`
	Forced           int    `json:"forced"`
	Aborted          int    `json:"aborted"`
	Backfill         int    `json:"backfill"`
	Advantage        int    `json:"advantage"`
	Strategy         int    `json:"strategy"`
	Decisions        int    `json:"decisions"`
	LearnerAdvantage [3]int `json:"learner_advantage,omitzero"`
	LearnerAttempts  [3]int `json:"learner_attempts,omitzero"`
	ExactTerminal    [3]int `json:"exact_terminal,omitzero"`
	ExactOpenShove   [3]int `json:"exact_open_shove,omitzero"`
	ArchiveAttempts  int    `json:"archive_attempts,omitempty"`
}

type byteCount int64

func (c *byteCount) Write(p []byte) (int, error) {
	*c += byteCount(len(p))
	return len(p), nil
}

// WriteShard seals staged bytes. A zero receipt on error requires the caller
// to discard the entire staged output; it is not legal to publish it.
func (c Collection) WriteShard(ctx context.Context, dst io.Writer, rules poker.Rules, starts []ScheduledStart,
	first int, epsilon float64, policy Policy, baseline Baseline,
) (ShardReceipt, error) {
	h := sha256.New()
	var size byteCount
	sink := io.MultiWriter(dst, h, &size)
	options := []parquet.WriterOption{parquet.Compression(&zstd.Codec{}), parquet.MaxRowsPerRowGroup(512)}
	out := ShardReceipt{Protocol: ShardProtocol, First: first}
	var write func([]HandRow, int32) (int, error)
	var closeWriter func() error
	if c.League != nil {
		out.Protocol = LeagueShardProtocol
		writer := parquet.NewGenericWriter[leagueHandRow](sink, options...)
		writer.SetKeyValueMetadata("pokerlab_schema", out.Protocol)
		write = func(rows []HandRow, lineup int32) (int, error) {
			records := make([]leagueHandRow, len(rows))
			for i, row := range rows {
				records[i] = leagueHandRow{row, lineup}
			}
			return writer.Write(records)
		}
		closeWriter = writer.Close
	} else {
		writer := parquet.NewGenericWriter[HandRow](sink, options...)
		writer.SetKeyValueMetadata("pokerlab_schema", out.Protocol)
		write = func(rows []HandRow, _ int32) (int, error) { return writer.Write(rows) }
		closeWriter = writer.Close
	}
	err := c.Episodes(ctx, rules, starts, first, epsilon, policy, baseline, func(index int, episode Episode) error {
		src := starts[index-first]
		records, err := handRows(c.Iteration, index, src, episode)
		if err != nil {
			return err
		}
		n, err := write(records, src.Roster.Pack(src.Traverser))
		if err != nil {
			return err
		}
		if n != len(records) {
			return io.ErrShortWrite
		}
		out.Episodes++
		if episode.Aborted {
			out.Aborted++
		} else if len(episode.Critic) == 0 {
			out.Forced++
		}
		if src.Class != src.Requested {
			out.Backfill++
		}
		out.Advantage += len(episode.Advantage)
		if c.League != nil {
			i := src.Roster[src.Traverser] - 1
			out.LearnerAdvantage[i] += len(episode.Advantage)
			out.ExactTerminal[i] += episode.ExactTerminal
			out.ExactOpenShove[i] += episode.ExactOpenShove
			out.LearnerAttempts[i]++
			for _, id := range src.Roster {
				if id > 3 {
					out.ArchiveAttempts++
					break
				}
			}
		}
		out.Strategy += len(episode.Strategy)
		out.Decisions += len(episode.Critic)
		return nil
	})
	closeErr := closeWriter()
	if err != nil {
		return ShardReceipt{}, err
	}
	if closeErr != nil {
		return ShardReceipt{}, closeErr
	}
	if err := ctx.Err(); err != nil {
		return ShardReceipt{}, err
	}
	out.Bytes, out.SHA256 = int64(size), fmt.Sprintf("%x", h.Sum(nil))
	return out, nil
}

func handRows(iteration, index int, start ScheduledStart, episode Episode) ([]HandRow, error) {
	if iteration < 1 || iteration > math.MaxInt32 || len(episode.Critic) != len(episode.Advantage)+len(episode.Strategy) {
		return nil, fmt.Errorf("invalid VR episode rows")
	}
	rows := make([]HandRow, 1, len(episode.Critic)+1)
	marker := HandRow{
		Iteration: int32(iteration), Episode: int64(index), Step: -1,
		Hand: int32(start.Boundary.Hand), Active: int32(start.Boundary.Active()), Source: int32(start.Class),
		Requested: int32(start.Requested), Traverser: int32(start.Traverser), Aborted: episode.Aborted,
		Payoff: episode.Payoff[:],
	}
	if episode.Aborted {
		if len(episode.Critic) != 0 || episode.Payoff != ([poker.Seats]float64{}) {
			return nil, fmt.Errorf("aborted VR episode has training data")
		}
		marker.Payoff = nil
	}
	rows[0] = marker
	encode := func(o *wire.Observation, allowEmpty bool) ([]byte, error) {
		if o == nil && allowEmpty {
			return nil, nil
		}
		if !o.GetExactBlindClock() || o.GetLegal() == 0 || o.GetLegal() > uint32(actionMask) {
			return nil, fmt.Errorf("invalid observation in sealed VR rows")
		}
		return proto.MarshalOptions{Deterministic: true}.Marshal(o)
	}
	var adv, pi int
	for i, t := range episode.Critic {
		var actor *wire.Observation
		var target []float64
		if t.Current.RelativeActor == 0 {
			if adv >= len(episode.Advantage) {
				return nil, fmt.Errorf("missing focal decision")
			}
			x := episode.Advantage[adv]
			actor, target = x.Observation, x.Target[:]
			adv++
		} else {
			if pi >= len(episode.Strategy) {
				return nil, fmt.Errorf("missing nonfocal decision")
			}
			x := episode.Strategy[pi]
			actor, target = x.Observation, x.Policy[:]
			pi++
		}
		if t.Done != (i == len(episode.Critic)-1) || t.Done && (t.Next.View != nil || t.NextActor != nil) ||
			!t.Done && t.Reward != 0 || t.Current.View.GetLegal() != actor.GetLegal() ||
			t.Action < 0 || t.Action >= poker.ActionCount || actor.GetLegal()&(1<<t.Action) == 0 {
			return nil, fmt.Errorf("invalid VR TD transition")
		}
		ob, err := encode(actor, false)
		if err != nil {
			return nil, err
		}
		q, err := encode(t.Current.View, false)
		if err != nil {
			return nil, err
		}
		next, err := encode(t.Next.View, t.Done)
		if err != nil {
			return nil, err
		}
		nextActor, err := encode(t.NextActor, t.Done)
		if err != nil {
			return nil, err
		}
		row := marker
		row.Step, row.Payoff = int32(i), nil
		row.Observation, row.Target, row.Relative, row.QView = ob, target, t.Current.RelativeActor, q
		row.Chosen, row.Done, row.Reward = int32(t.Action), t.Done, t.Reward
		row.NextQ, row.NextActor, row.NextRel = next, nextActor, t.Next.RelativeActor
		rows = append(rows, row)
	}
	return rows, nil
}
