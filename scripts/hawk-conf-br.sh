#!/usr/bin/env bash
# Confirmation best response (conf_BR): the reference V9 exploitability metric.
#
# A fresh BR is trained against two frozen copies of the target, then measured
# against the same two copies. The win rate (and its seeded standard error) is
# the number to compare across iterations; it is not a training gate, so this
# script never writes br-ready.
#
# Reference budgets: 80 000 roots, 2 400 steps, eta_step 0.004, eta_reg 0,
# eta_anchor 0.004. Change them with HAWK_CONF_ROOTS / HAWK_CONF_STEPS.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
py="$1"; work="$2"; target="$3"; iteration="$4"
[[ $py = /* && -x $py && $work = /* && -f $target ]] || {
  echo "usage: $0 /abs/python /abs/workdir /abs/target.pt iteration" >&2
  exit 2
}
mkdir -p "$work/bin" "$work/conf-rows"
go build -o "$work/bin/hawk-collect" ./cmd/hawk-collect
go build -o "$work/bin/hawk-arena" ./cmd/hawk-arena
api="${HAWK_API:-http://127.0.0.1:8788}"
run_name="${POKERLAB_HAWK_RUN:-vr-hawk-v24}"
roots="${HAWK_CONF_ROOTS:-80000}"
steps="${HAWK_CONF_STEPS:-2400}"
batch="${HAWK_CONF_BATCH:-256}"
workers="${HAWK_CONF_WORKERS:-512}"
# The collector counts tournament hands, a root is roughly one per two hands.
hands=$(( roots * 2 ))
br="$work/conf-br-$iteration.pt"
rows="$work/conf-rows/$iteration"
train="$work/conf-train-$iteration"
rm -rf "$rows" "$train"
cp "$target" "$br"
echo "=== conf_BR: collect ~$roots roots ($hands hands) against the target" >&2
env CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 "$work/bin/hawk-collect" \
  --python "$py" --model "$target" --a2 "$target" --opponents v2 --out "$rows" \
  --hands "$hands" --workers "$workers" --iteration "$iteration" --seed "$((700000 + iteration))" \
  --device cuda --rollouts 4 --runouts 24 --successful-roots \
  --street-quotas 32,24,22,22 --stack-pool 300,500
epochs=$(awk -v s="$steps" -v b="$batch" -v n="$hands" 'BEGIN { rows=n*2.8; e=s*b/rows; if (e < 1) e=1; printf "%d", (e==int(e)?e:int(e)+1) }')
echo "=== conf_BR: fit $epochs epoch(s) for about $steps steps" >&2
env CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$py" -B -m neural_agent.vr.hawk_v2_train "$rows" "$br" "$train" \
    --iteration "$iteration" --epochs "$epochs" --batch "$batch" --microbatch "$batch" \
    --mode mirror --eta 0.05 --eta-step 0.004 --eta-reg 0.004 \
    --reg-reference "$br" --parent "$br" --lr 3e-4 --weight-decay 1e-5 \
    --entropy-beta 0.01 --entropy-threshold 0.1 --device cuda \
    --api "$api" --run "$run_name" --head br --line "conf"
model="$train/model-$epochs.pt"
tournaments="${HAWK_CONF_TOURNAMENTS:-98304}"
echo "=== conf_BR: arena $tournaments vs 2 frozen copies" >&2
three=$("$work/bin/hawk-arena" --python "$py" --players "$model,$target,$target" \
  --tournaments "$tournaments" --workers "$workers" --seed-by-id \
  --json "$work/conf-br-3max-$iteration.json" --label conf-br --names "BR,target,target" 2>&1 | tail -1)
hu=$("$work/bin/hawk-arena" --python "$py" --heads-up --challenger "$model" --opponent "$target" \
  --tournaments "$tournaments" --workers "$workers" --seed-by-id \
  --json "$work/conf-br-hu-$iteration.json" --label conf-br-hu --names "BR,target,target" 2>&1 | tail -1)
echo "$three" >&2
echo "$hu" >&2
w3=$(printf '%s\n' "$three" | sed -n 's/.*win_rate=\([0-9.]*\).*/\1/p')
wh=$(printf '%s\n' "$hu" | sed -n 's/.*win_rate=\([0-9.]*\).*/\1/p')
se3=$(awk -v w="${w3:-0}" -v n="$tournaments" 'BEGIN { printf "%.6f", sqrt(w*(1-w)/n) }')
seh=$(awk -v w="${wh:-0}" -v n="$tournaments" 'BEGIN { printf "%.6f", sqrt(w*(1-w)/n) }')
printf '{"iteration":%d,"roots":%d,"steps":%d,"conf_br_3max":%s,"conf_br_3max_se":%s,"conf_br_hu":%s,"conf_br_hu_se":%s,"tournaments":%d}\n' \
  "$iteration" "$roots" "$steps" "${w3:-0}" "$se3" "${wh:-0}" "$seh" "$tournaments" \
  | tee "$work/conf-br-$iteration.json"
