#!/usr/bin/env bash
# Measure one policy against the baseline at decision-grade precision.
#
#   3-max: 16384 tournaments vs 2 x baseline   (SE ~ 0.37pp)
# --workers 64 is part of the protocol: the hand seed mixes the worker index.
#   HU:    16384 matches     vs baseline       (SE ~ 0.39pp)
#
# Prints a markdown row and appends it to results.md.
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
py="$1"
model="$2"
tag="${3:-$(basename "$(dirname "$model")")}"
a2="${HAWK_BASELINE:-$HOME/.local/share/pokerlab/playground-vr/vr-spin3x4-league-v17-20261204/i00236-a2/model.pt}"
bin="${HAWK_ARENA_BIN:-/tmp/opencode/hawk-arena-measure}"
[[ $py = /* && -x $py && -f $model && -f $a2 ]] || {
  echo "usage: $0 /abs/python /abs/model.pt [tag]" >&2
  exit 2
}
go build -o "$bin" ./cmd/hawk-arena
tours="${HAWK_MEASURE_TOURNAMENTS:-16384}"
workers="${HAWK_MEASURE_WORKERS:-64}"
seed_arg=()
if [[ ${HAWK_SEED_BY_ID:-0} == 1 ]]; then seed_arg+=(--seed-by-id); fi
three=$("$bin" --python "$py" --players "$model,$a2,$a2" --tournaments "$tours" --workers "$workers" \
  --label "$tag" --names "$tag,baseline,baseline" "${seed_arg[@]}" 2>&1 | sed -n 's/.*win_rate=\([0-9.]*\) bb_per_hand=\([0-9.-]*\).*/\1 \2/p')
hu=$("$bin" --python "$py" --heads-up --challenger "$model" --opponent "$a2" --tournaments "$tours" \
  --workers "$workers" --label "$tag-hu" --names "$tag,baseline,baseline" "${seed_arg[@]}" 2>&1 | sed -n 's/.*win_rate=\([0-9.]*\) bb_per_hand=\([0-9.-]*\).*/\1 \2/p')
set -- $three
w3=${1:-0}; b3=${2:-0}
set -- $hu
wh=${1:-0}; bh=${2:-0}
row=$(printf '| %s | %s | %+.4f | %s | %+.4f |' "$tag" "$w3" "$b3" "$wh" "$bh")
echo "$row"
if ! grep -q '^| tag |' results.md 2>/dev/null; then
  printf '| tag | 3-max win | 3-max bb | HU win | HU bb |\n|---|---:|---:|---:|---:|\n' >> results.md
fi
echo "$row" >> results.md
