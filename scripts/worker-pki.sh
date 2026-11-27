#!/usr/bin/env bash
# First-time issuance for a dedicated PokerLab deployment (OpenSSL 3).
set -euo pipefail
umask 077

if [[ $# != 2 ]]; then
    echo "usage: bash scripts/worker-pki.sh NEW_DIRECTORY DNS:api.private.example|IP:10.23.0.10" >&2
    exit 2
fi

out=$1
san=$2
if [[ ! $san =~ ^DNS:[a-zA-Z0-9][a-zA-Z0-9.-]*$ && ! $san =~ ^IP:[a-fA-F0-9:.]+$ ]]; then
    echo "supply one literal DNS name or IP address for the API certificate" >&2
    exit 2
fi

# Intentionally fail rather than reuse or overwrite an existing PKI.
mkdir -- "$out"
cd -- "$out"
mkdir ca api neural traverser
openssl req -new -x509 -nodes -newkey ec -pkeyopt ec_paramgen_curve:P-256 \
    -days 365 -sha256 -subj '/CN=PokerLab worker CA' \
    -addext 'basicConstraints=critical,CA:TRUE,pathlen:0' \
    -addext 'keyUsage=critical,keyCertSign,cRLSign' \
    -keyout ca/key.pem -out ca/ca.pem

issue() {
    local role=$1 usage=$2 subject_alt_name=$3
    openssl req -new -nodes -newkey ec -pkeyopt ec_paramgen_curve:P-256 -sha256 \
        -subj "/CN=PokerLab $role" -keyout "$role/key.pem" -out "$role/csr.pem"
    openssl x509 -req -sha256 -days 90 -in "$role/csr.pem" -CA ca/ca.pem -CAkey ca/key.pem \
        -CAcreateserial -out "$role/cert.pem" -extfile <(cat <<EOF
basicConstraints = critical,CA:FALSE
keyUsage = critical,digitalSignature
extendedKeyUsage = $usage
subjectAltName = $subject_alt_name
EOF
)
    rm -- "$role/csr.pem"
    cp ca/ca.pem "$role/ca.pem"
}

issue api serverAuth "$san"
issue neural clientAuth 'URI:urn:pokerlab:worker:neural'
issue traverser clientAuth 'URI:urn:pokerlab:worker:traverser'
echo "Issued 90-day certificates. Keep ca/key.pem offline; deploy only each role's directory."
