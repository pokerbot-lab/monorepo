package objectstore

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"pokerlab/internal/ledger"
	"pokerlab/internal/wire"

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
	if err := s.StreamRegistered(ctx, s.Ref(a.Name), &staged); err != nil || staged.String() != "rows" {
		t.Fatalf("read-only copy did not deliver the committed Strategy bytes: %v", err)
	}
	if err := s.StreamRegistered(ctx, "s3://foreign/weights.pt", &staged); err == nil {
		t.Fatal("allowed an unregistered reference to be copied")
	}
	stage, err := s.Stage(ctx, "weights.pt")
	if err != nil {
		t.Fatal(err)
	}
	defer s.CleanupStage(ctx, stage)
	index, err := s.Index(ctx, stage, []string{s.Ref(a.Name)})
	if err != nil {
		t.Fatal(err)
	}
	var sample wire.ArtifactLink
	indexBytes := send(http.MethodGet, index.Url, "")
	if index.Sha256 != sha(string(indexBytes)) ||
		json.Unmarshal(indexBytes, &sample) != nil || string(send(http.MethodGet, sample.Url, "")) != "rows" {
		t.Fatal("signed dataset index did not resolve to correct bytes")
	}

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
	if err := s.Verify(ctx, bad); err == nil || s.Name("s3://foreign/weights.pt") != "" {
		t.Fatal("accepted invalid committed metadata")
	}
	fork, err := Open(ctx, fmt.Sprintf("minio-fork-test-%d", time.Now().UnixNano()), Bucket(), false)
	if err != nil {
		t.Fatal(err)
	}
	defer fork.RemoveArtifact(context.WithoutCancel(ctx), a.Name)
	defer fork.RemoveArtifact(context.WithoutCancel(ctx), model.Name)
	if err := fork.CopyVerified(ctx, s, a); err != nil || fork.Ref(a.Name) == s.Ref(a.Name) {
		t.Fatalf("failed to clone into a separate namespace: %v", err)
	}
	if err := fork.CopyVerified(ctx, s, a); err == nil {
		t.Fatal("overwrote a copied artifact")
	}
	if err := fork.CopyVerified(ctx, s, bad); err == nil {
		t.Fatal("copied checkpoint did not detect a bad digest")
	}
}
