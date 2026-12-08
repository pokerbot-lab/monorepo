#!/usr/bin/env bash
# Train the optional Hawk BR-lite policy against a frozen V2 snapshot.
# The BR network is a separate policy: it collects external-sampling targets
# with itself at the traverser seat and trains on softmax(advantage/temperature).
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
py="$1"; work="$2"; current="$3"; iteration="$4"; hands="${5:-20000}"
[[ $py = /* && -x $py && $work = /* && -f $current ]] || {
  echo "usage: $0 /abs/python /abs/workdir /abs/current.pt iteration [hands]" >&2
  exit 2
}
mkdir -p "$work/bin" "$work/br-rows"
go build -o "$work/bin/hawk-collect" ./cmd/hawk-collect
br="$work/br.pt"
[[ -f $br ]] || cp "$current" "$br"
rows="$work/br-rows/$iteration"; train="$work/br-train-$iteration"
rm -rf "$rows" "$train"
env CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 "$work/bin/hawk-collect" \
  --python "$py" --model "$br" --a2 "$current" --out "$rows" \
  --hands "$hands" --workers 256 --iteration "$iteration" --seed "$((900000 + iteration))" --device cuda
env CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$py" -B -m neural_agent.vr.hawk_v2_train "$rows" "$br" "$train" \
    --iteration "$iteration" --reservoir 1000000 --epochs 1 --batch 2048 --microbatch 1024 \
    --mode br --br-temperature 0.05 --weight-decay 1e-5 --entropy-beta 0 --device cuda
cp "$train/model-1.pt" "$br"
touch "$work/br-ready"
echo "BR ready: $br" >&2
