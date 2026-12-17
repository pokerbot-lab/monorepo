#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
base="$HOME/.local/state/hawk-v2"
root="$base/v29-grid10"
py="$PWD/.venv-cuda/bin/python"
mkdir -p "$root"
exec 8>>"$root/generation.lock"
flock -n 8
case "${1:-}" in
  prepare)
    export CUDA_VISIBLE_DEVICES=''
    exec "$py" -B -m neural_agent.vr.hawk_v29 "$root" prepare ;;
  br3) w="$root/main-3"; [[ ! -e "$w/br-3" ]] ;;
  main4) w="$root/main-4"; [[ -f "$root/main-3/br-3/gate.json" ]] ;;
  main4-br4) w="$root/main-4"; [[ ! -e "$root/generation-3" && ! -e "$root/main-3/br-3" ]] ;;
  resume-main4-br4) w="$root/main-4"; [[ -d "$w/round-1/rows" && ! -e "$w/round-1/train" && ! -e "$w/round-1/rows-fast" ]] ;;
  resume-packed) w="$root/main-4"; [[ -d "$w/round-1/rows-fast" && ! -e "$w/round-1/train" && ! -e "$w/round-1/rows-packed" ]] ;;
  *) echo "usage: bash scripts/hawk-grid10.sh prepare|br3|main4|main4-br4|resume-main4-br4|resume-packed" >&2; exit 2 ;;
esac
# A suspended V28 daemon also owns this lock. Do not run two training pools.
exec 9>>"$base/v28/generation.lock"
flock -n 9 || { echo "V28 still active or suspended" >&2; exit 1; }
[[ -z ${HAWK_POOL_SOCKET:-} ]]
if [[ "$1" == main4* ]]; then
  mkdir "$w"
  install -m 400 "$root/main-3/rules.json" "$w/rules.json"
fi
pool="$w/pool"
export HAWK_POOL_PACKED=1
if [[ "$1" == resume-main4-br4 ]]; then
  export HAWK_POOL_PACKED=0
  pool="$w/pool-fast"
  sha256sum -c "$w/inputs.sha256"
  sha256sum "$w/hawk-collect-fast" "$w/wta.json" "$w/round-1/rows"/decisions-*.jsonl >"$w/resume.sha256"
elif [[ "$1" == resume-packed ]]; then
  pool="$w/pool-packed"
  sha256sum -c "$w/inputs.sha256" "$w/resume.sha256"
  sha256sum "$w/hawk-collect-packed" "$w/hawk-arena-packed" "$w/wta.json" \
    "$w/round-1/rows-fast"/decisions-*.jsonl >"$w/packed.sha256"
else
  go build -o "$w/hawk-collect" ./cmd/hawk-collect
  go build -o "$w/hawk-arena" ./cmd/hawk-arena
  sha256sum "$w/rules.json" "$w/hawk-collect" "$w/hawk-arena" >"$w/inputs.sha256"
fi
mkdir "$pool"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HAWK_POOL_MODELS=14 GOMEMLIMIT=5GiB GOGC=50
command=("$py" -Bu -m neural_agent.vr.hawk_v29 "$root" "$1")
if [[ "$1" == resume-packed ]]; then
  # Compare both transports on this daemon before committing any new labels.
  export HAWK_BENCH_POLICY="$root/generation-3/Main3.pt" HAWK_BENCH_TIMING=1
  command=(bash -ec 'go test -count=1 -v -run "^TestPackedParity$" ./internal/hawkpool; exec "$@"' _ "${command[@]}")
fi
exec bash scripts/hawk-pool-run.sh "$py" "$pool" -- "${command[@]}" >>"$w/run.log" 2>&1
