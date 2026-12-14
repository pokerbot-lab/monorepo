#!/usr/bin/env bash
# Train a fresh Hawk BR-lite policy against the current V2 snapshot.
#
# BR is a separate policy network. Every invocation:
#   1. archives the previous BR;
#   2. re-forks the current policy weights into br.pt;
#   3. collects only BR-vs-current hands (--opponents v2);
#   4. trains with the Advantage-Weighted Regression target;
#   5. evaluates BR as the hero against two current copies and heads-up;
#      the gate needs a 3-max edge and must not lose the heads-up matchup.
# br-ready is written only when the measured win rate clears the threshold.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
py="$1"; work="$2"; current="$3"; iteration="$4"; hands="${5:-5000}"
[[ $py = /* && -x $py && $work = /* && -f $current ]] || {
  echo "usage: $0 /abs/python /abs/workdir /abs/current.pt iteration [hands]" >&2
  exit 2
}
mkdir -p "$work/bin" "$work/br-rows" "$work/br-archive" "$work/br-pool"
go build -o "$work/bin/hawk-collect" ./cmd/hawk-collect
go build -o "$work/bin/hawk-arena" ./cmd/hawk-arena
br="$work/br.pt"
# The exploiter target: defaults to the policy being forked, but can be pinned
# to a fixed opponent (for example the baseline) to train a best response.
opponent="${HAWK_BR_OPPONENT:-$current}"
api="${HAWK_API:-http://127.0.0.1:8788}"
run_name="${POKERLAB_HAWK_RUN:-vr-hawk-v24}"
if [[ -f $br ]]; then
  cp "$br" "$work/br-archive/br-before-$iteration.pt"
fi
cp "$current" "$br"
cp "$br" "$work/br-initial-$iteration.pt"
rm -f "$work/br-ready" "$work/br-weak"
temperature="${HAWK_BR_TEMPERATURE:-0.1}"
br_lr="${HAWK_BR_LR:-5e-5}"
br_head_lr="${HAWK_BR_HEAD_LR:-2e-4}"
br_epochs="${HAWK_BR_EPOCHS:-2}"
br_rounds="${HAWK_BR_ROUNDS:-3}"
kl_beta="${HAWK_BR_KL_BETA:-0}"
regret_state="$work/br-regret-$iteration.npz"
rm -f "$regret_state"
br_tournament="${HAWK_BR_TOURNAMENT:-0}"
br_rollouts="${HAWK_BR_ROLLOUTS:-4}"
br_runouts="${HAWK_BR_RUNOUTS:-16}"
br_hu_mix="${HAWK_BR_HU_MIX:-0}"
br_spread_min="${HAWK_BR_SPREAD_MIN:-0}"
br_tau="${HAWK_BR_TAU:-0.045}"
awr_clip="${HAWK_BR_AWR_CLIP:-0.15}"
br_mode="${HAWK_BR_MODE:-awr}"
br_reservoir="${HAWK_BR_RESERVOIR:-1000000}"
br_batch="${HAWK_BR_BATCH:-256}"
mode_tau="${HAWK_BR_MODE_TAU:-0.5}"
br_freeze_feature="${HAWK_BR_FREEZE_FEATURE:-0}"
for round in $(seq 1 "$br_rounds"); do
  rows="$work/br-rows/$iteration-$round"; train="$work/br-train-$iteration-$round"
  rm -rf "$rows" "$train"
  echo "=== BR round $round / $br_rounds: collect $hands" >&2
  collect_args=(--python "$py" --model "$br" --a2 "$opponent" --opponents v2 --out "$rows" --rollouts "$br_rollouts" --runouts "$br_runouts" --hu-mix "$br_hu_mix" --successful-roots)
  if [[ $br_tournament == 1 ]]; then collect_args+=(--br-tournament); fi
  env CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 "$work/bin/hawk-collect" "${collect_args[@]}" \
    --hands "$hands" --workers 256 --iteration "$iteration" --seed "$((900000 + iteration*10 + round))" --device cuda
  if [[ -n $br_tau ]]; then awr_tau="$br_tau"; elif (( round <= 2 )); then awr_tau=0.03; else awr_tau=0.04; fi
  freeze_arg=()
  if [[ $br_freeze_feature == 1 ]]; then freeze_arg+=(--freeze-feature-projection); fi
  echo "=== BR round $round / $br_rounds: fit $br_epochs epochs (tau=$awr_tau)" >&2
  env CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$py" -B -m neural_agent.vr.hawk_v2_train "$rows" "$br" "$train" \
      --iteration "$iteration" --reservoir "$br_reservoir" --epochs "$br_epochs" --batch "$br_batch" --microbatch "$br_batch" \
      --mode "$br_mode" --aggregate --awr-tau "$awr_tau" --awr-clip "$awr_clip" --spread-weight-min "$br_spread_min" --br-temperature "$mode_tau" \
      --lr "$br_lr" --lr-head "$br_head_lr" --reference "$br" --kl-beta "$kl_beta" \
      --freeze-encoder --unfreeze-encoder --weight-decay 1e-5 --entropy-beta 0 --device cuda \
      --api "$api" --run "$run_name" --head br --line "br-I$round" "${freeze_arg[@]}"
  cp "$train/model-$br_epochs.pt" "$br"
done

tournaments="${HAWK_BR_ARENA_TOURNAMENTS:-98304}"
# 64 workers keeps every arena on the same seed stream as hawk-measure.sh;
# the tournament seed mixes the worker index, so the worker count must match.
workers="${HAWK_BR_ARENA_WORKERS:-64}"
min_rate="${HAWK_BR_MIN_WIN_RATE:-0.345}"
hu_rate="${HAWK_BR_HU_GATE:-0.50}"
echo "=== BR arena: $tournaments tournaments vs current" >&2
arena_json="$work/br-arena-$iteration.json"
arena_out=$("$work/bin/hawk-arena" --python "$py" --challenger "$br" --opponent "$opponent" \
  --tournaments "$tournaments" --workers "$workers" --json "$arena_json" --label br --lineup "BR / current / current" --names "BR,current,current" 2>&1 | tail -1)
echo "$arena_out" >&2
win=$(printf '%s\n' "$arena_out" | sed -n 's/.*win_rate=\([0-9.]*\).*/\1/p')
roi=$(printf '%s\n' "$arena_out" | sed -n 's/.*roi=\(-\?[0-9.]*\).*/\1/p')
bb=$(printf '%s\n' "$arena_out" | sed -n 's/.*bb_per_hand=\(-\?[0-9.]*\).*/\1/p')
if [[ -z $win ]]; then
  echo "BR arena produced no win rate; not marking BR ready" >&2
  touch "$work/br-weak"
  exit 1
fi
se=$(awk -v w="$win" -v n="$tournaments" 'BEGIN { printf "%.6f", sqrt(w * (1 - w) / n) }')
hu_tournaments="${HAWK_BR_HU_MATCHES:-98304}"
hu_json="$work/br-hu-$iteration.json"
hu_out=$("$work/bin/hawk-arena" --python "$py" --heads-up --challenger "$br" --opponent "$opponent" \
  --tournaments "$hu_tournaments" --workers "$workers" --json "$hu_json" --label br-hu \
  --lineup "BR / current" --names "BR,current,current" 2>&1 | tail -1)
echo "$hu_out" >&2
hu=$(printf '%s\n' "$hu_out" | sed -n 's/.*win_rate=\([0-9.]*\).*/\1/p')
printf '{"iteration":%d,"temperature":%s,"win_rate":%s,"stderr":%s,"roi":%s,"bb_per_hand":%s,"tournaments":%d,"hu_win_rate":%s,"hu_tournaments":%d}\n' \
  "$iteration" "$temperature" "$win" "$se" "${roi:-0}" "${bb:-0}" "$tournaments" "${hu:-0}" "$hu_tournaments" > "$work/br-gate-$iteration.json"
if (( tournaments >= 16384 && hu_tournaments >= 16384 )) && awk -v w="$win" -v m="$min_rate" -v b="${bb:-0}" -v h="${hu:-0}" -v hm="$hu_rate" 'BEGIN { exit !(w >= m && b > 0 && h >= hm) }'; then
  if [[ -f $arena_json ]]; then
    "$py" -B -c 'import json,sys; p=sys.argv[1]; d=json.load(open(p)); d.update(run="vr-hawk-v24", iteration=int(sys.argv[2])); open(p,"w").write(json.dumps(d))' "$arena_json" "$iteration"
    curl -fsS -X POST "http://127.0.0.1:8788/api/v1/ingest/arena" -H 'Content-Type: application/json' --data-binary "@$arena_json" >/dev/null || true
  fi
  cp -f "$br" "$work/br-pool/br-ready-$iteration.pt"
  touch "$work/br-ready"
  echo "BR ready: $br (3max=$win se=$se >= $min_rate, hu=$hu >= $hu_rate)" >&2
else
  touch "$work/br-weak"
  echo "BR weak: 3max=$win se=$se < $min_rate or hu=$hu < $hu_rate; not adding to the pool" >&2
fi
