#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
root="$HOME/.local/state/hawk-v2/v28"
w="$root/main-3"
g="$root/generation-2"
py="$PWD/.venv-cuda/bin/python"
[[ -z ${HAWK_POOL_SOCKET:-} && -f "$g/BR2.pt" ]]
exec 8>>"$root/generation.lock"
flock -n 8
exec 9>>"$w/run.lock"
flock -n 9
(cd "$g" && sha256sum -c SHA256SUMS)
sha256sum -c "$w/inputs.sha256" "$w/Main3.sha256"
mkdir "$w/br-3"
mkdir "$w/br-3/pool"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HAWK_POOL_MODELS=4 GOMEMLIMIT=5GiB GOGC=50
exec bash scripts/hawk-pool-run.sh "$py" "$w/br-3/pool" -- \
  "$py" -Bu -m neural_agent.vr.hawk_v28 "$w" BR2 --response >"$w/br-3/run.log" 2>&1
