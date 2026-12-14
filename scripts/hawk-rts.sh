#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
w="$HOME/.local/state/hawk-v2/v26/main-1"
out="$w/rts-live-v1"
mkdir -p "$out/pool"
exec 8>>"$out/arena.lock"
flock -n 8
if [[ ! -x "$out/hawk-arena" ]]; then
  go build -o "$out/hawk-arena" ./cmd/hawk-arena
  sha256sum "$out/hawk-arena" "$w/wta.json" config/spin3x4-live.json > "$out/inputs.sha256"
fi
echo "Waiting for V26 to release the GPU"
exec 9>>"$w/run.lock"
flock 9
test -s "$w/br-1/gate.json"
sha256sum -c "$w/Main1.sha256" "$out/inputs.sha256"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 HAWK_POOL_MODELS=1
py="$PWD/.venv-cuda/bin/python"
exec bash scripts/hawk-pool-run.sh "$py" "$out/pool" -- \
  "$py" -B scripts/hawk_rts_arena.py "$out"
