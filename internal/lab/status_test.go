package lab

import (
	"context"
	"encoding/json"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"

	"github.com/coder/websocket"
)

func TestDashboardSnapshot(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	b := neural.NewBatcher(ctx, neural.Config{}, nil)
	defer b.Close()
	m := NewMonitor("test-run", 2, b)
	var counts cfr.Counters
	m.Stage(1, "traverse", "regrets", "shards", 2, &counts)
	counts.Shards.Add(1)
	counts.Examples.Add(42)
	server := httptest.NewServer(m.HTTP())
	defer server.Close()
	socket, _, err := websocket.Dial(ctx, "ws"+strings.TrimPrefix(server.URL, "http")+"/ws", nil)
	if err != nil {
		t.Fatal(err)
	}
	defer socket.CloseNow()
	_, data, err := socket.Read(ctx)
	if err != nil {
		t.Fatal(err)
	}
	var snap Status
	if err := json.Unmarshal(data, &snap); err != nil {
		t.Fatal(err)
	}
	if snap.Stage != "traverse" || snap.Done != 1 || snap.Total != 2 || snap.Examples != 42 {
		t.Fatalf("invalid initial snapshot: %+v", snap)
	}
}
