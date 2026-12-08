#!/usr/bin/env bash
# Iterative Hawk V2 loop: collect 20k with the current policy, one mirror-ascent
# pass, package the new policy. Never touches the production v23 run.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
py="$1"; work="$2"; cycles="${3:-10}"
[[ $py = /* && -x $py && $work = /* ]] || { echo "usage: $0 /abs/python /abs/workdir [cycles]" >&2; exit 2; }
mkdir -p "$work" "$work/bin"
go build -o "$work/bin/hawk-collect" ./cmd/hawk-collect
model="$work/initial.pt"
if [[ ! -f $model ]]; then echo "put the initial V2 policy at $model" >&2; exit 2; fi
archive="${POKERLAB_PLAYGROUND_VR_ARCHIVE:-$HOME/.local/share/pokerlab/playground-vr}"
a2="$archive/vr-spin3x4-league-v17-20261204/i00236-a2/model.pt"
[[ -f $a2 ]] || { echo "missing A2 I236 bundle: $a2" >&2; exit 2; }
for i in $(seq 1 "$cycles"); do
  rows="$work/rows-$i.jsonl"; train="$work/train-$i"
  echo "=== cycle $i collect" >&2
  env CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 "$work/bin/hawk-collect" "$py" "$model" "$a2" "$rows" 512
  echo "=== cycle $i mirror ascent" >&2
  env CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$py" -B -m neural_agent.vr.hawk_v2_train "$rows" "$model" "$train" \
      --rows-limit 500000 --iterations 1 --batch 2048 --microbatch 1024 --eta 0.01 --device cuda
  model="$train/model-1.pt"
  echo "=== cycle $i package" >&2
  "$py" -B -m neural_agent.vr.hawk_bundle "$model" "$archive/vr-hawk-v2/i$(printf '%05d' "$i")-pi" \
    --run vr-hawk-v2 --iteration "$i"
  rm -f "$rows"
done
echo "Hawk V2 cycles complete: $model"
