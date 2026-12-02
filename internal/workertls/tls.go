// Package workertls authenticates the workers on the gRPC broker.
package workertls

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"fmt"
	"net"
	"os"
	"strconv"
	"strings"

	"pokerlab/internal/vrwire"
	"pokerlab/internal/wire"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/peer"
	"google.golang.org/grpc/status"
)

type Files struct {
	CA, Cert, Key string
}

const (
	neuralRole   = "urn:pokerlab:worker:neural"
	traverseRole = "urn:pokerlab:worker:traverser"
)

func (f Files) Enabled() bool { return f != (Files{}) }

func (f Files) Validate() error {
	if f.Enabled() && (f.CA == "" || f.Cert == "" || f.Key == "") {
		return fmt.Errorf("--tls-ca, --tls-cert and --tls-key must be supplied together")
	}
	return nil
}

// ValidateAddress restricts plaintext to numeric loopback, without a DNS
// lookup or a wildcard bind. A listener may request an ephemeral port.
func ValidateAddress(addr string, secure, listen bool) (loopback bool, err error) {
	host, port, err := net.SplitHostPort(addr)
	n, numberErr := strconv.ParseUint(port, 10, 16)
	if err != nil || numberErr != nil || host == "" || strings.ContainsAny(host, " /\\\t\r\n") || (!listen && n == 0) {
		return false, fmt.Errorf("worker endpoint must be a host:port (bracket IPv6 addresses)")
	}
	loopback = net.ParseIP(host).IsLoopback()
	if !secure && !loopback {
		return false, fmt.Errorf("gRPC without mTLS requires a numeric loopback address")
	}
	return loopback, nil
}

func (f Files) load() (tls.Certificate, *x509.CertPool, error) {
	if err := f.Validate(); err != nil {
		return tls.Certificate{}, nil, err
	}
	keypair, err := tls.LoadX509KeyPair(f.Cert, f.Key)
	if err != nil {
		return tls.Certificate{}, nil, fmt.Errorf("load worker TLS certificate/key: %w", err)
	}
	pem, err := os.ReadFile(f.CA)
	if err != nil {
		return tls.Certificate{}, nil, fmt.Errorf("read worker TLS CA: %w", err)
	}
	pool := x509.NewCertPool()
	if !pool.AppendCertsFromPEM(pem) {
		return tls.Certificate{}, nil, fmt.Errorf("worker TLS CA file has no PEM certificates")
	}
	return keypair, pool, nil
}

func (f Files) ServerOptions() ([]grpc.ServerOption, error) {
	if !f.Enabled() {
		return nil, nil
	}
	pair, pool, err := f.load()
	if err != nil {
		return nil, err
	}
	return []grpc.ServerOption{
		grpc.Creds(credentials.NewTLS(&tls.Config{
			MinVersion: tls.VersionTLS12, Certificates: []tls.Certificate{pair},
			ClientCAs: pool, ClientAuth: tls.RequireAndVerifyClientCert,
		})),
		grpc.StreamInterceptor(authorizeStream),
		// All current broker RPCs are streams; fail closed for future unary RPCs.
		grpc.UnaryInterceptor(func(context.Context, any, *grpc.UnaryServerInfo, grpc.UnaryHandler) (any, error) {
			return nil, status.Error(codes.PermissionDenied, "worker RPC is not authorized")
		}),
	}, nil
}

func (f Files) ClientCredentials(addr string) (credentials.TransportCredentials, error) {
	if _, err := ValidateAddress(addr, f.Enabled(), false); err != nil {
		return nil, err
	}
	if !f.Enabled() {
		return insecure.NewCredentials(), nil
	}
	pair, pool, err := f.load()
	if err != nil {
		return nil, err
	}
	return credentials.NewTLS(&tls.Config{
		MinVersion: tls.VersionTLS12, Certificates: []tls.Certificate{pair}, RootCAs: pool,
	}), nil
}

func authorizeStream(srv any, stream grpc.ServerStream, info *grpc.StreamServerInfo, handle grpc.StreamHandler) error {
	var role string
	switch info.FullMethod {
	case wire.Neural_Connect_FullMethodName, vrwire.Worker_Connect_FullMethodName:
		role = neuralRole
	case wire.Traverser_Connect_FullMethodName:
		role = traverseRole
	default:
		return status.Error(codes.PermissionDenied, "worker RPC is not authorized")
	}
	p, ok := peer.FromContext(stream.Context())
	if !ok {
		return status.Error(codes.Unauthenticated, "verified worker certificate required")
	}
	t, ok := p.AuthInfo.(credentials.TLSInfo)
	if !ok || len(t.State.VerifiedChains) == 0 || len(t.State.VerifiedChains[0]) == 0 {
		return status.Error(codes.Unauthenticated, "verified worker certificate required")
	}
	leaf := t.State.VerifiedChains[0][0]
	// A trusted issuer alone is not an identity: only a dedicated worker leaf
	// with one exact role URI and an explicit clientAuth usage can enter.
	for _, usage := range leaf.ExtKeyUsage {
		if usage == x509.ExtKeyUsageClientAuth && !leaf.IsCA &&
			len(leaf.URIs) == 1 && leaf.URIs[0].String() == role {
			return handle(srv, stream)
		}
	}
	return status.Error(codes.PermissionDenied, "worker certificate is not authorized for this RPC")
}
