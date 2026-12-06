#!/usr/bin/env bash
# Two disposable local containers; never connect the fixture to deployed storage.
set -euo pipefail
cd "$(dirname "$0")/.."
python=${1:?usage: vr-test-restart.sh /path/to/venv/bin/python}
python=$(command -v "$python")
[[ $python = /* && -x $python ]] || { echo "expected an absolute executable Python path" >&2; exit 2; }

pg= minio=
cleanup() {
  for container in "$minio" "$pg"; do
    if [[ -n $container ]]; then docker rm -fv "$container" >/dev/null || :; fi
  done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
pw=$("$python" -c 'import secrets; print(secrets.token_hex(24))')
image() {
  VR_POSTGRES_PASSWORD=fixture VR_MINIO_PASSWORD=fixture \
    docker compose -f compose.vr-storage.yaml config --images "$1"
}
pg=$(docker run -d -p 127.0.0.1::5432 -e POSTGRES_PASSWORD="$pw" "$(image postgres)")
minio=$(docker run -d -p 127.0.0.1::9000 -e MINIO_ROOT_USER=fixture -e MINIO_ROOT_PASSWORD="$pw" \
  "$(image minio)" server /data)
pg_port=$(docker port "$pg" 5432/tcp)
s3_port=$(docker port "$minio" 9000/tcp)
ready() {
  docker exec "$pg" pg_isready -qh 127.0.0.1 -U postgres &&
    curl --noproxy '*' -fsS --max-time 2 "http://$s3_port/minio/health/ready" >/dev/null 2>&1
}
for ((i=0; i<60; i++)); do
  if ready; then break; fi
  sleep 1
done
ready || { echo "isolated storage did not become ready" >&2; exit 1; }

# The Go test passes only signed URLs to its private CPU worker. Do not copy
# production environment variables into the test (including Python children).
env -i HOME="$HOME" PATH="$PATH" TMPDIR="${TMPDIR:-/tmp}" \
  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 \
  POKERLAB_VR_TEST_DSN="postgres://postgres:$pw@$pg_port/postgres?sslmode=disable" \
  POKERLAB_VR_TEST_PYTHON="$python" POKERLAB_S3_ENDPOINT="http://$s3_port" \
  POKERLAB_S3_ACCESS_KEY=fixture POKERLAB_S3_SECRET_KEY="$pw" \
  go test -json -count=1 -timeout=8m -run '^TestLeagueWarmStartSignedAndExactRestart$' ./internal/vrrun |
  "$python" -c '
import json, sys
passed = False
for line in sys.stdin:
    event = json.loads(line)
    if event.get("Action") == "output":
        print(event["Output"], end="")
    elif event.get("Test") == "TestLeagueWarmStartSignedAndExactRestart" and event["Action"] == "pass":
        passed = True
if not passed:
    sys.exit("restart test did not pass (skipped, missing or failed)")
'
