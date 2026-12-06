package objectstore

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"pokerlab/internal/ledger"

	"github.com/minio/minio-go/v7"
)

func TestMinIOSignedDataAndImmutableCheckpoint(t *testing.T) {
	if os.Getenv("POKERLAB_TEST_MINIO") != "1" {
		t.Skip("set POKERLAB_TEST_MINIO=1 and S3 settings to run the MinIO integration test")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	s, err := Open(ctx, fmt.Sprintf("minio-test-%d", time.Now().UnixNano()), Bucket(), true)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		for _, name := range []string{"sample.parquet", "weights.pt"} {
			_ = s.client.RemoveObject(ctx, s.bucket, s.key(name), minio.RemoveObjectOptions{})
		}
	}()
	sha := func(value string) string {
		h := sha256.Sum256([]byte(value))
		return hex.EncodeToString(h[:])
	}
	send := func(method, url, body string) []byte {
		t.Helper()
		req, err := http.NewRequestWithContext(ctx, method, url, strings.NewReader(body))
		if err != nil {
			t.Fatal("build signed request")
		}
		res, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal("signed request failed")
		}
		defer res.Body.Close()
		if res.StatusCode != http.StatusOK {
			t.Fatalf("signed request failed: HTTP %d", res.StatusCode)
		}
		b, err := io.ReadAll(res.Body)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	a := ledger.Artifact{Name: "sample.parquet", Bytes: 4, Digest: sha("rows")}
	p := filepath.Join(t.TempDir(), a.Name)
	if err := os.WriteFile(p, []byte("rows"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := s.PutFile(ctx, p, a); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Download(ctx, s.Ref(a.Name)); err == nil {
		t.Fatal("issued GET before registering the committed object")
	}
	s.Register(a)
	var staged bytes.Buffer
	if err := s.StreamVerified(ctx, a, &staged); err != nil || staged.String() != "rows" {
		t.Fatalf("verified read did not deliver the committed bytes: %v", err)
	}
	if _, err := s.Download(ctx, "s3://foreign/weights.pt"); err == nil {
		t.Fatal("issued GET for a foreign reference")
	}
	stage, err := s.StageFor(ctx, "weights.pt", time.Hour)
	if err != nil {
		t.Fatal(err)
	}
	defer s.CleanupStage(ctx, stage)
	send(http.MethodPut, stage.PutURL, "weights")
	model, err := s.CommitUpload(ctx, stage, "weights.pt", sha("weights"))
	if err != nil {
		t.Fatal(err)
	}
	s.Register(model)
	send(http.MethodPut, stage.PutURL, "changed") // Existing PUT may still write staging only.
	if _, err := s.CommitUpload(ctx, stage, "weights.pt", sha("changed")); err == nil {
		t.Fatal("a staged PUT overwrote the final model")
	}
	link, err := s.Download(ctx, s.Ref(model.Name))
	if err != nil || string(send(http.MethodGet, link.Url, "")) != "weights" {
		t.Fatal("committed model changed")
	}
	bad := model
	bad.Digest = sha("changed")
	if err := s.Verify(ctx, bad); err == nil {
		t.Fatal("accepted invalid committed metadata")
	}
	league, err := Open(ctx, fmt.Sprintf("minio-league-test-%d", time.Now().UnixNano()), Bucket(), false)
	if err != nil {
		t.Fatal(err)
	}
	const parent = "league-parent-R.pt"
	defer league.RemoveArtifact(context.WithoutCancel(ctx), parent)
	if err := league.CopyVerifiedAs(ctx, s, model, parent); err != nil {
		t.Fatal(err)
	}
	if err := league.CopyVerifiedAs(ctx, s, model, parent); err != nil {
		t.Fatalf("retry of sealed warm start: %v", err)
	}
	if err := league.CopyVerifiedAs(ctx, s, bad, parent); err == nil {
		t.Fatal("warm-start retry accepted a different digest")
	}
}
