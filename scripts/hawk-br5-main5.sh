#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
root="$HOME/.local/state/hawk-v2/v29-grid10"
py="$PWD/.venv-cuda/bin/python"
if [[ ${1:-} == inside ]]; then
    : "${HAWK_POOL_SOCKET:?}"
    "$py" -Bu -m neural_agent.vr.hawk_br5 finish "$root/main-4"
    exec "$py" -Bu -m neural_agent.vr.hawk_main5 "$root"
fi
exec 8>"$root/generation.lock" 9>"$root/../v28/generation.lock"
flock -n 8
flock -n 9
export HAWK_POOL_PACKED=1 HAWK_POOL_MODELS=15 HAWK_MAX_BATCH=448 HAWK_CUDA_FRACTION=0.60
export GOMEMLIMIT=5GiB GOGC=50 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir "$root/pool-br5-main5"
exec scripts/hawk-pool-run.sh "$py" "$root/pool-br5-main5" -- bash scripts/hawk-br5-main5.sh inside
