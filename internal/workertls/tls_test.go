package workertls

import (
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"math/big"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"testing"
	"time"

	"pokerlab/internal/wire"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"
)

func TestAddress(t *testing.T) {
	for _, test := range []struct {
		addr           string
		secure, listen bool
		ok             bool
	}{
		{"127.0.0.1:0", false, true, true},
		{"127.0.0.1:0", false, false, false},
		{"[::1]:8786", false, false, true},
		{"localhost:8786", false, false, false},
		{"0.0.0.0:8786", false, true, false},
		{"10.23.0.10:8786", false, false, false},
		{"api.private.example:8786", true, false, true},
		{"10.23.0.10:8786", true, true, true},
		{"https://api.private.example:8786", true, false, false},
	} {
		_, err := ValidateAddress(test.addr, test.secure, test.listen)
		if (err == nil) != test.ok {
			t.Errorf("%s (TLS %v, listen %v): %v", test.addr, test.secure, test.listen, err)
		}
	}
	if _, err := (Files{CA: "only-ca.pem"}).ServerOptions(); err == nil {
		t.Fatal("partial TLS setup accepted")
	}
}

type handlers struct {
	wire.UnimplementedNeuralServer
}

func (handlers) Connect(s wire.Neural_ConnectServer) error { return s.Send(&wire.Request{Id: 1}) }

type traversalHandler struct {
	wire.UnimplementedTraverserServer
}

func (traversalHandler) Connect(s wire.Traverser_ConnectServer) error {
	return s.Send(&wire.TraverseCommand{})
}

func TestMTLSRoleAndEndpointVerification(t *testing.T) {
	var serial int64
	cert := func(parent *x509.Certificate, signer *ecdsa.PrivateKey, usages []x509.ExtKeyUsage, roles ...string) (*x509.Certificate, *ecdsa.PrivateKey) {
		t.Helper()
		serial++
		key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
		if err != nil {
			t.Fatal(err)
		}
		now := time.Now()
		template := &x509.Certificate{SerialNumber: big.NewInt(serial), Subject: pkix.Name{CommonName: neuralRole},
			NotBefore: now.Add(-time.Minute), NotAfter: now.Add(time.Hour),
			KeyUsage: x509.KeyUsageDigitalSignature, ExtKeyUsage: usages, BasicConstraintsValid: true}
		if parent == nil {
			template.IsCA = true
			template.KeyUsage |= x509.KeyUsageCertSign
			parent, signer = template, key
		}
		if len(usages) > 0 && usages[0] == x509.ExtKeyUsageServerAuth {
			template.IPAddresses = []net.IP{net.ParseIP("127.0.0.1")}
		}
		for _, role := range roles {
			u, err := url.Parse(role)
			if err != nil {
				t.Fatal(err)
			}
			template.URIs = append(template.URIs, u)
		}
		data, err := x509.CreateCertificate(rand.Reader, template, parent, &key.PublicKey, signer)
		if err != nil {
			t.Fatal(err)
		}
		parsed, err := x509.ParseCertificate(data)
		if err != nil {
			t.Fatal(err)
		}
		return parsed, key
	}
	write := func(dir, file, kind string, der []byte) string {
		t.Helper()
		path := filepath.Join(dir, file)
		if err := os.WriteFile(path, pem.EncodeToMemory(&pem.Block{Type: kind, Bytes: der}), 0600); err != nil {
			t.Fatal(err)
		}
		return path
	}
	ca, caKey := cert(nil, nil, nil)
	otherCA, otherKey := cert(nil, nil, nil)
	files := func(leaf *x509.Certificate, key *ecdsa.PrivateKey) Files {
		t.Helper()
		dir := t.TempDir()
		der, err := x509.MarshalECPrivateKey(key)
		if err != nil {
			t.Fatal(err)
		}
		return Files{write(dir, "ca.pem", "CERTIFICATE", ca.Raw),
			write(dir, "cert.pem", "CERTIFICATE", leaf.Raw), write(dir, "key.pem", "EC PRIVATE KEY", der)}
	}
	api, apiKey := cert(ca, caKey, []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth})
	security, err := files(api, apiKey).ServerOptions()
	if err != nil {
		t.Fatal(err)
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	srv := grpc.NewServer(security...)
	wire.RegisterNeuralServer(srv, handlers{})
	wire.RegisterTraverserServer(srv, traversalHandler{})
	go func() { _ = srv.Serve(ln) }()
	t.Cleanup(func() { srv.Stop(); ln.Close() })
	addr := ln.Addr().String()
	clientAuth := []x509.ExtKeyUsage{x509.ExtKeyUsageClientAuth}
	neuralFiles := files(cert(ca, caKey, clientAuth, neuralRole))
	creds := func(f Files) credentials.TransportCredentials {
		t.Helper()
		c, err := f.ClientCredentials(addr)
		if err != nil {
			t.Fatal(err)
		}
		return c
	}
	neural := creds(neuralFiles)
	traverser := creds(files(cert(ca, caKey, clientAuth, traverseRole)))
	noRole := creds(files(cert(ca, caKey, clientAuth)))
	bothRoles := creds(files(cert(ca, caKey, clientAuth, neuralRole, traverseRole)))
	noUsage := creds(files(cert(ca, caKey, nil, neuralRole)))
	foreign := creds(files(cert(otherCA, otherKey, clientAuth, neuralRole)))
	pair, roots, err := neuralFiles.load()
	if err != nil {
		t.Fatal(err)
	}
	untrusted := x509.NewCertPool()
	untrusted.AddCert(otherCA)
	for _, test := range []struct {
		name      string
		creds     credentials.TransportCredentials
		traverser bool
		want      codes.Code
	}{
		{"neural accepted", neural, false, codes.OK},
		{"traverser accepted", traverser, true, codes.OK},
		{"traverser cannot impersonate neural", traverser, false, codes.PermissionDenied},
		{"neural cannot impersonate traverser", neural, true, codes.PermissionDenied},
		{"common name alone is not a role", noRole, false, codes.PermissionDenied},
		{"ambiguous role rejected", bothRoles, false, codes.PermissionDenied},
		{"clientAuth usage required", noUsage, false, codes.PermissionDenied},
		{"foreign client issuer", foreign, false, codes.Unavailable},
		{"plaintext is rejected", insecure.NewCredentials(), false, codes.Unavailable},
		{"client certificate required", credentials.NewTLS(&tls.Config{RootCAs: roots}), false, codes.Unavailable},
		{"wrong server name", credentials.NewTLS(&tls.Config{RootCAs: roots, Certificates: []tls.Certificate{pair},
			ServerName: "wrong.example"}), false, codes.Unavailable},
		{"untrusted API issuer", credentials.NewTLS(&tls.Config{RootCAs: untrusted, Certificates: []tls.Certificate{pair}}),
			false, codes.Unavailable},
	} {
		t.Run(test.name, func(t *testing.T) {
			conn, err := grpc.NewClient("passthrough:///"+addr, grpc.WithTransportCredentials(test.creds), grpc.WithNoProxy())
			if err != nil {
				t.Fatal(err)
			}
			defer conn.Close()
			ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
			defer cancel()
			if test.traverser {
				var s wire.Traverser_ConnectClient
				s, err = wire.NewTraverserClient(conn).Connect(ctx)
				if err == nil {
					_, err = s.Recv()
				}
			} else {
				var s wire.Neural_ConnectClient
				s, err = wire.NewNeuralClient(conn).Connect(ctx)
				if err == nil {
					_, err = s.Recv()
				}
			}
			if got := status.Code(err); got != test.want {
				t.Fatalf("got %s; want %s: %v", got, test.want, err)
			}
		})
	}
}
