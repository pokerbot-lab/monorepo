#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
root="$HOME/.local/state/hawk-v2/v29-grid10"
w="$root/br-6"
py="$PWD/.venv-cuda/bin/python"
exec 8>>"$root/generation.lock" 9>>"$root/../v28/generation.lock"
flock -n 8
flock -n 9
case "${1:-}" in
  prepare)
    exec "$py" -Bu -m neural_agent.vr.hawk_br6 prepare "$root" ;;
  smoke)
    out=$(mktemp -d "$w/smoke.XXXXXX")
    export HAWK_POOL_DEVICE=cpu ;;
  train)
    out="$w/run"
    mkdir "$out"
    export HAWK_POOL_DEVICE=cuda ;;
  *) echo "usage: bash scripts/hawk-br6.sh prepare|smoke|train" >&2; exit 2 ;;
esac
export HAWK_POOL_PACKED=1 HAWK_POOL_MODELS=3 HAWK_MAX_BATCH=448 HAWK_CUDA_FRACTION=0.60
export GOMEMLIMIT=5GiB GOGC=50 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
echo "BR6 output: $out"
mkdir "$out/pool"
exec scripts/hawk-pool-run.sh "$py" "$out/pool" -- "$py" -Bu -m neural_agent.vr.hawk_br6 "$1" "$root" "$out" >>"$out/run.log" 2>&1
