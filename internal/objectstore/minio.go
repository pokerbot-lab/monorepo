package objectstore

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"net/url"
	"os"
	"regexp"
	"strings"
	"sync"
	"time"

	"pokerlab/internal/ledger"
	"pokerlab/internal/wire"

	"github.com/minio/minio-go/v7"
	"github.com/minio/minio-go/v7/pkg/credentials"
)

const linkTTL = 6 * time.Hour
const maxCheckpointSize = 1 << 30

var segment = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,200}$`)

type Store struct {
	client *minio.Client
	bucket string
	prefix string
	mu     sync.Mutex
	known  map[string]ledger.Artifact
	signed map[string]cachedLink
}

type cachedLink struct {
	at   time.Time
	link *wire.ArtifactLink
}

func Requested() bool { return os.Getenv("POKERLAB_S3_ENDPOINT") != "" }

func Bucket() string {
	if bucket := os.Getenv("POKERLAB_S3_BUCKET"); bucket != "" {
		return bucket
	}
	return "pokerlab"
}

func Open(ctx context.Context, runID, bucket string, createBucket bool) (*Store, error) {
	u, err := url.Parse(os.Getenv("POKERLAB_S3_ENDPOINT"))
	if err != nil || u == nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" ||
		(u.Path != "" && u.Path != "/") || u.User != nil || u.RawQuery != "" || u.Fragment != "" {
		return nil, fmt.Errorf("POKERLAB_S3_ENDPOINT must be the HTTP(S) server origin")
	}
	access, secret := os.Getenv("POKERLAB_S3_ACCESS_KEY"), os.Getenv("POKERLAB_S3_SECRET_KEY")
	if access == "" || secret == "" || !segment.MatchString(runID) {
		return nil, fmt.Errorf("S3 credentials and a valid run ID are required")
	}
	client, err := minio.New(u.Host, &minio.Options{Creds: credentials.NewStaticV4(access, secret, ""),
		Secure: u.Scheme == "https", Region: "us-east-1", BucketLookup: minio.BucketLookupPath})
	if err != nil {
		return nil, err
	}
	check, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	ok, err := client.BucketExists(check, bucket)
	if err != nil {
		return nil, fmt.Errorf("check MinIO bucket: %w", err)
	}
	if !ok {
		if !createBucket {
			return nil, fmt.Errorf("resume requires the original MinIO bucket")
		}
		if err := client.MakeBucket(check, bucket, minio.MakeBucketOptions{}); err != nil &&
			minio.ToErrorResponse(err).Code != "BucketAlreadyOwnedByYou" {
			return nil, fmt.Errorf("create MinIO bucket: %w", err)
		}
	}
	return &Store{client: client, bucket: bucket, prefix: "runs/" + runID + "/",
		known: make(map[string]ledger.Artifact), signed: make(map[string]cachedLink)}, nil
}

func (s *Store) Ref(name string) string { return "s3://" + s.bucket + "/" + s.key(name) }
func (s *Store) key(name string) string { return s.prefix + "artifacts/" + name }

func (s *Store) Name(ref string) string {
	base := "s3://" + s.bucket + "/" + s.prefix + "artifacts/"
	name, ok := strings.CutPrefix(ref, base)
	if !ok || !segment.MatchString(name) {
		return ""
	}
	return name
}

func (s *Store) Register(a ledger.Artifact) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.known[a.Name] = a
}

func (s *Store) lookup(ref string) (ledger.Artifact, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	a := s.known[s.Name(ref)]
	if a.Name == "" {
		return a, fmt.Errorf("artifact is not committed in this run: %s", ref)
	}
	return a, nil
}

func (s *Store) Download(ctx context.Context, ref string) (*wire.ArtifactLink, error) {
	a, err := s.lookup(ref)
	if err != nil {
		return nil, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if cached := s.signed[a.Name]; cached.link != nil && time.Since(cached.at) < linkTTL/2 {
		return cached.link, nil
	}
	link, err := s.sign(ctx, s.key(a.Name), a.Digest, a.Bytes)
	if err == nil {
		s.signed[a.Name] = cachedLink{time.Now(), link}
	}
	return link, err
}

func (s *Store) sign(ctx context.Context, key, sha string, size int64) (*wire.ArtifactLink, error) {
	u, err := s.client.PresignedGetObject(ctx, s.bucket, key, linkTTL, nil)
	if err != nil {
		return nil, err
	}
	return &wire.ArtifactLink{Url: u.String(), Sha256: sha, Size: size}, nil
}

func (s *Store) ensureAbsent(ctx context.Context, name string) error {
	_, err := s.client.StatObject(ctx, s.bucket, s.key(name), minio.StatObjectOptions{})
	if err == nil {
		return fmt.Errorf("refusing to overwrite immutable artifact: %s", name)
	}
	if e := minio.ToErrorResponse(err); e.Code != "NoSuchKey" && e.Code != "NotFound" {
		return err
	}
	return nil
}

func (s *Store) PutFile(ctx context.Context, path string, a ledger.Artifact) error {
	if err := s.ensureAbsent(ctx, a.Name); err != nil {
		return err
	}
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	info, err := s.client.PutObject(ctx, s.bucket, s.key(a.Name), f, a.Bytes,
		minio.PutObjectOptions{ContentType: "application/octet-stream", UserMetadata: map[string]string{"sha256": a.Digest}})
	if err != nil {
		return err
	}
	if info.Size != a.Bytes {
		return fmt.Errorf("unexpected object size for %s", a.Name)
	}
	return nil
}

// CopyVerifiedAs preserves a warm-start dependency under its own immutable
// name. A retry is only accepted if the previously copied bytes still verify.
func (s *Store) CopyVerifiedAs(ctx context.Context, source *Store, a ledger.Artifact, name string) error {
	if s.prefix == source.prefix || s.bucket != source.bucket || !segment.MatchString(a.Name) ||
		!segment.MatchString(name) || a.Bytes <= 0 {
		return fmt.Errorf("invalid named artifact copy")
	}
	dest := a
	dest.Name = name
	if _, err := s.client.StatObject(ctx, s.bucket, s.key(name), minio.StatObjectOptions{}); err == nil {
		return s.Verify(ctx, dest)
	} else if resp := minio.ToErrorResponse(err); resp.Code != "NoSuchKey" && resp.Code != "NotFound" {
		return err
	}
	if err := source.Verify(ctx, a); err != nil {
		return err
	}
	_, err := s.client.CopyObject(ctx,
		minio.CopyDestOptions{Bucket: s.bucket, Object: s.key(name), ReplaceMetadata: true,
			UserMetadata: map[string]string{"sha256": a.Digest}},
		minio.CopySrcOptions{Bucket: source.bucket, Object: source.key(a.Name)})
	if err != nil {
		return err
	}
	return s.Verify(ctx, dest)
}

type Stage struct {
	upload string
	PutURL string
}

func (s *Store) StageFor(ctx context.Context, name string, ttl time.Duration) (Stage, error) {
	// name is already unique per persisted attempt. Only the staging key
	// (not the final object) is signed for worker writes.
	stage := Stage{upload: s.prefix + "staging/" + name}
	u, err := s.client.PresignedPutObject(ctx, s.bucket, stage.upload, ttl)
	if err != nil {
		return stage, err
	}
	stage.PutURL = u.String()
	return stage, nil
}

func (s *Store) CommitUpload(ctx context.Context, stage Stage, name, sha string) (ledger.Artifact, error) {
	info, err := s.client.StatObject(ctx, s.bucket, stage.upload, minio.StatObjectOptions{})
	if err != nil {
		return ledger.Artifact{}, fmt.Errorf("read staged checkpoint: %w", err)
	}
	if info.Size <= 0 || info.Size > maxCheckpointSize {
		return ledger.Artifact{}, fmt.Errorf("invalid staged checkpoint size")
	}
	if err := s.ensureAbsent(ctx, name); err != nil {
		return ledger.Artifact{}, err
	}
	_, err = s.client.CopyObject(ctx,
		minio.CopyDestOptions{Bucket: s.bucket, Object: s.key(name), ReplaceMetadata: true,
			UserMetadata: map[string]string{"sha256": sha}},
		minio.CopySrcOptions{Bucket: s.bucket, Object: stage.upload, MatchETag: info.ETag})
	if err != nil {
		return ledger.Artifact{}, err
	}
	a := ledger.Artifact{Name: name, Digest: sha, Bytes: info.Size}
	return a, s.Verify(ctx, a)
}

func (s *Store) Verify(ctx context.Context, a ledger.Artifact) error {
	return s.StreamVerified(ctx, a, io.Discard)
}

// StreamVerified checks a committed object while writing to caller-owned
// staging. Callers must not publish the output unless verification succeeds.
func (s *Store) StreamVerified(ctx context.Context, a ledger.Artifact, dst io.Writer) error {
	if !segment.MatchString(a.Name) || a.Bytes <= 0 {
		return fmt.Errorf("invalid committed object metadata")
	}
	object, err := s.client.GetObject(ctx, s.bucket, s.key(a.Name), minio.GetObjectOptions{})
	if err != nil {
		return err
	}
	defer object.Close()
	stat, err := object.Stat()
	if err != nil {
		return fmt.Errorf("committed object %s: %w", a.Name, err)
	}
	if stat.Size != a.Bytes {
		return fmt.Errorf("committed object size differs: %s", a.Name)
	}
	h := sha256.New()
	n, err := io.Copy(io.MultiWriter(dst, h), io.LimitReader(object, a.Bytes+1))
	if err != nil {
		return err
	}
	if n != a.Bytes || hex.EncodeToString(h.Sum(nil)) != a.Digest {
		return fmt.Errorf("committed object digest differs: %s", a.Name)
	}
	return nil
}

// VerifiedDownload signs committed bytes after checking the ledger receipt.
func (s *Store) VerifiedDownload(ctx context.Context, a ledger.Artifact) (*wire.ArtifactLink, error) {
	if err := s.Verify(ctx, a); err != nil {
		return nil, err
	}
	return s.sign(ctx, s.key(a.Name), a.Digest, a.Bytes)
}

func (s *Store) RemoveArtifact(ctx context.Context, name string) error {
	if !segment.MatchString(name) {
		return fmt.Errorf("invalid artifact name")
	}
	if err := s.client.RemoveObject(ctx, s.bucket, s.key(name), minio.RemoveObjectOptions{}); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.known, name)
	delete(s.signed, name)
	return nil
}

func (s *Store) CleanupStage(ctx context.Context, stage Stage) {
	ctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 4*time.Second)
	defer cancel()
	if stage.upload != "" {
		_ = s.client.RemoveObject(ctx, s.bucket, stage.upload, minio.RemoveObjectOptions{})
	}
}
