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

	"pokerlab/internal/vrwire"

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
	vrwire.UnimplementedWorkerServer
}

func (handlers) Connect(s vrwire.Worker_ConnectServer) error { return s.Send(&vrwire.Request{Id: 1}) }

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
	vrwire.RegisterWorkerServer(srv, handlers{})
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
	traverser := creds(files(cert(ca, caKey, clientAuth, "urn:pokerlab:worker:traverser")))
	noRole := creds(files(cert(ca, caKey, clientAuth)))
	bothRoles := creds(files(cert(ca, caKey, clientAuth, neuralRole, "urn:pokerlab:worker:traverser")))
	noUsage := creds(files(cert(ca, caKey, nil, neuralRole)))
	foreign := creds(files(cert(otherCA, otherKey, clientAuth, neuralRole)))
	pair, roots, err := neuralFiles.load()
	if err != nil {
		t.Fatal(err)
	}
	untrusted := x509.NewCertPool()
	untrusted.AddCert(otherCA)
	for _, test := range []struct {
		name  string
		creds credentials.TransportCredentials
		want  codes.Code
	}{
		{"neural accepted", neural, codes.OK},
		{"traverser cannot impersonate neural", traverser, codes.PermissionDenied},
		{"common name alone is not a role", noRole, codes.PermissionDenied},
		{"ambiguous role rejected", bothRoles, codes.PermissionDenied},
		{"clientAuth usage required", noUsage, codes.PermissionDenied},
		{"foreign client issuer", foreign, codes.Unavailable},
		{"plaintext is rejected", insecure.NewCredentials(), codes.Unavailable},
		{"client certificate required", credentials.NewTLS(&tls.Config{RootCAs: roots}), codes.Unavailable},
		{"wrong server name", credentials.NewTLS(&tls.Config{RootCAs: roots, Certificates: []tls.Certificate{pair},
			ServerName: "wrong.example"}), codes.Unavailable},
		{"untrusted API issuer", credentials.NewTLS(&tls.Config{RootCAs: untrusted, Certificates: []tls.Certificate{pair}}),
			codes.Unavailable},
	} {
		t.Run(test.name, func(t *testing.T) {
			conn, err := grpc.NewClient("passthrough:///"+addr, grpc.WithTransportCredentials(test.creds), grpc.WithNoProxy())
			if err != nil {
				t.Fatal(err)
			}
			defer conn.Close()
			ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
			defer cancel()
			s, err := vrwire.NewWorkerClient(conn).Connect(ctx)
			if err == nil {
				_, err = s.Recv()
			}
			if got := status.Code(err); got != test.want {
				t.Fatalf("got %s; want %s: %v", got, test.want, err)
			}
		})
	}
}
