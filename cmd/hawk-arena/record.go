package main

import (
	"bufio"
	"compress/gzip"
	"encoding/base64"
	"encoding/json"
	"os"
	"strings"
	"sync"

	poker "github.com/pokerbot-lab/poker-core/game"
)

// Trajectory recorder for direct policy optimisation. Every decision of the
// tracked seat is written together with the behaviour log-probability, so a
// later PPO pass can form importance ratios; one result line closes each
// tournament episode.
type recorder struct {
	mu      sync.Mutex
	file    *os.File
	gz      *gzip.Writer
	buf     *bufio.Writer
	tracked int
}

type recordDecision struct {
	Kind   string  `json:"k"`
	Tour   int64   `json:"t"`
	Street int     `json:"s"`
	Obs    string  `json:"o"`
	Action int     `json:"a"`
	Logp   float64 `json:"lp"`
}

type recordResult struct {
	Kind   string  `json:"k"`
	Tour   int64   `json:"t"`
	Profit float64 `json:"r"`
	Winner int     `json:"w"`
}

func openRecorder(path string, tracked int) (*recorder, error) {
	f, err := os.Create(path)
	if err != nil {
		return nil, err
	}
	r := &recorder{file: f, tracked: tracked}
	if strings.HasSuffix(path, ".gz") {
		r.gz = gzip.NewWriter(f)
		r.buf = bufio.NewWriterSize(r.gz, 1<<20)
	} else {
		r.buf = bufio.NewWriterSize(f, 1<<20)
	}
	return r, nil
}

func (r *recorder) decision(tour int64, player, street int, obs []byte, action int, logp float64) {
	if r == nil || player != r.tracked {
		return
	}
	body, err := json.Marshal(recordDecision{
		Kind: "d", Tour: tour, Street: street, Action: action, Logp: logp,
		Obs: base64.StdEncoding.EncodeToString(obs),
	})
	if err != nil {
		return
	}
	r.mu.Lock()
	r.buf.Write(body)
	r.buf.WriteByte('\n')
	r.mu.Unlock()
}

func (r *recorder) result(tour int64, profit float64, winner int) {
	if r == nil {
		return
	}
	body, err := json.Marshal(recordResult{Kind: "r", Tour: tour, Profit: profit, Winner: winner})
	if err != nil {
		return
	}
	r.mu.Lock()
	r.buf.Write(body)
	r.buf.WriteByte('\n')
	r.mu.Unlock()
}

func (r *recorder) close() {
	if r == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.buf.Flush()
	if r.gz != nil {
		r.gz.Close()
	}
	r.file.Close()
}

// boundaryRecorder writes one line per tournament with the pre-blind stacks at
// every hand boundary and the seat that eventually won. The WTA trainer turns
// that into P(win | stack) and enforces monotonicity.
type boundaryRecorder struct {
	mu sync.Mutex
	f  *os.File
	w  *bufio.Writer
}

type boundaryTournament struct {
	// B holds one row per hand boundary: stacks, button, level, clock, hand,
	// current BB, next BB, hands to the level, hands per level, start stack.
	B [][12]int `json:"b"`
	// M maps each seat to the player index, so the trainer can condition the
	// win probability on the tracked player instead of pooling both sides.
	M      [3]int `json:"m"`
	Winner int    `json:"w"`
}

func openBoundaries(path string) (*boundaryRecorder, error) {
	f, err := os.Create(path)
	if err != nil {
		return nil, err
	}
	return &boundaryRecorder{f: f, w: bufio.NewWriterSize(f, 1<<20)}, nil
}

func (r *boundaryRecorder) tournament(rows [][12]int, seats [poker.Seats]int, winner int) {
	if r == nil || len(rows) == 0 {
		return
	}
	body, err := json.Marshal(boundaryTournament{B: rows, M: [3]int{seats[0], seats[1], seats[2]}, Winner: winner})
	if err != nil {
		return
	}
	r.mu.Lock()
	r.w.Write(body)
	r.w.WriteByte('\n')
	r.mu.Unlock()
}

func (r *boundaryRecorder) close() {
	if r == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.w.Flush()
	r.f.Close()
}
