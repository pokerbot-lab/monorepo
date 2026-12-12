#!/usr/bin/env bash
# Chunked collection: run the collector in several short-lived processes.
#
# The collector's resident set grows with the number of roots processed
# (~260 KB per attempt in our measurements, far above the Go heap), so a single
# 45k-hand process reaches double-digit GB. Each chunk exits and releases the
# process, which bounds the peak.
#
#   scripts/hawk-collect-chunked.sh /abs/python /abs/workdir /abs/out hands chunk [collector args...]
#
# A `--seed N` in the collector args is advanced by one per chunk, so chunks
# sample independent hands instead of replaying the same deal.
set -euo pipefail
cd "$(dirname "$0")/.."
py="$1"; work="$2"; out="$3"; hands="$4"; chunk="$5"; shift 5
bin="${HAWK_COLLECT_BIN:-$work/bin/hawk-collect}"
[[ $py = /* && -x $py && $work = /* ]] || {
  echo "usage: $0 /abs/python /abs/workdir /abs/out hands chunk [args...]" >&2
  exit 2
}
args=()
seed=""
while (($#)); do
  case "$1" in
    --seed) seed="$2"; shift 2 ;;
    *) args+=("$1"); shift ;;
  esac
done
if [[ -z $seed ]]; then
  echo "hawk-collect-chunked: pass --seed N so chunks differ" >&2
  exit 2
fi
rm -rf "$out"
mkdir -p "$out"
remaining="$hands"
part=0
while (( remaining > 0 )); do
  n=$chunk
  (( n > remaining )) && n="$remaining"
  part=$((part + 1))
  echo "=== chunk $part: $n hands (seed $((seed + part - 1)))" >&2
  env GOMEMLIMIT="${GOMEMLIMIT:-4GiB}" GOGC="${GOGC:-50}" \
    "$bin" "${args[@]}" --seed "$((seed + part - 1))" --out "$out/chunk-$part" --hands "$n"
  remaining=$((remaining - n))
done
