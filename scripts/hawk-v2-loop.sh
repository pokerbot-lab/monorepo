#!/usr/bin/env bash
# Iterative Hawk V2 loop: collect tournament target hands with a 65/25/10
# opponent pool, add them to a bounded replay, train one Mirror Ascent epoch,
# evaluate on fresh holdout roots and package the new policy.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
py="$1"; work="$2"; cycles="${3:-10}"
[[ $py = /* && -x $py && $work = /* ]] || { echo "usage: $0 /abs/python /abs/workdir [cycles]" >&2; exit 2; }
mkdir -p "$work/bin" "$work/rows" "$work/holdout" "$work/br-pool"
if [[ -n ${HAWK_COLLECTOR_BIN:-} && -x ${HAWK_COLLECTOR_BIN:-} ]]; then
  cp "$HAWK_COLLECTOR_BIN" "$work/bin/hawk-collect"
else
  go build -o "$work/bin/hawk-collect" ./cmd/hawk-collect
fi
if [[ -n ${HAWK_API_BIN:-} && -x ${HAWK_API_BIN:-} ]]; then
  cp "$HAWK_API_BIN" "$work/bin/hawk-api"
else
  go build -o "$work/bin/hawk-api" ./cmd/hawk-api
fi
if [[ -n ${HAWK_ARENA_BIN:-} && -x ${HAWK_ARENA_BIN:-} ]]; then
  cp "$HAWK_ARENA_BIN" "$work/bin/hawk-arena"
else
  go build -o "$work/bin/hawk-arena" ./cmd/hawk-arena
fi
api="${HAWK_API:-http://127.0.0.1:8788}"
run_name="${POKERLAB_HAWK_RUN:-vr-hawk-v24}"
if ! curl -fsS "$api/api/v1/live" >/dev/null 2>&1; then
  set -a
  [[ -f .env ]] && . ./.env
  set +a
  if [[ -z ${POKERLAB_POSTGRES_DSN:-} && -n ${VR_POSTGRES_PASSWORD:-} ]]; then
    export POKERLAB_POSTGRES_DSN="postgres://pokerlab_vr:${VR_POSTGRES_PASSWORD}@127.0.0.1:15488/pokerlab_vr?sslmode=disable"
  fi
  nohup "$work/bin/hawk-api" --run "$run_name" --iterations "$cycles" --http "${api#http://}" > "$work/api.log" 2>&1 &
  echo $! > "$work/api.pid"
fi
model="${HAWK_MODEL:-$work/initial.pt}"
if [[ ! -f $model ]]; then echo "put the initial V2 policy at $model" >&2; exit 2; fi
archive="${POKERLAB_PLAYGROUND_VR_ARCHIVE:-$HOME/.local/share/pokerlab/playground-vr}"
a2="${POKERLAB_HAWK_A2:-$archive/vr-spin3x4-league-v17-20261204/i00236-a2/model.pt}"
[[ -f $a2 ]] || { echo "missing A2 I236 bundle: $a2" >&2; exit 2; }
hof="${POKERLAB_HAWK_HOF:-$archive/vr-hawk-v2,$work/br-archive}"
bundle_dir="${POKERLAB_HAWK_BUNDLE_DIR:-$archive/$run_name}"
hands="${HAWK_HANDS:-12000}"
workers="${HAWK_WORKERS:-512}"
hold_hands="${HAWK_HOLDOUT_HANDS:-1000}"
hold_workers="${HAWK_HOLDOUT_WORKERS:-128}"
keep_iterations="${HAWK_KEEP_ITERATIONS:-3}"
if (( keep_iterations < 2 || keep_iterations > 5 )); then
  echo "HAWK_KEEP_ITERATIONS must be 2..5" >&2
  exit 2
fi
arena_tournaments="${HAWK_ARENA_TOURNAMENTS:-1000}"
start_cycle="${HAWK_START_CYCLE:-1}"
arena_workers="${HAWK_ARENA_WORKERS:-128}"
br_every="${HAWK_BR_EVERY:-10}"
gate_arena_tournaments="${HAWK_ARENA_GATE_TOURNAMENTS:-4096}"
eta="${HAWK_ETA:-0.05}"
eta_min="${HAWK_ETA_MIN:-0.001}"
eta_reg="${HAWK_ETA_REG:-0.015}"
# The reference V9 uses eta_step = eta_reg + 0.002 across its six-iteration
# epoch and keeps the step term on; a zero step term was our own shortcut.
eta_step="${HAWK_ETA_STEP:-$(awk -v r="$eta_reg" 'BEGIN { printf "%.4f", r + 0.002 }')}"
epochs="${HAWK_EPOCHS:-2}"
runouts="${HAWK_RUNOUTS:-24}"
lr="${HAWK_LR:-3e-4}"
lr_min="${HAWK_LR_MIN:-0}"
lr_head="${HAWK_LR_HEAD:-1e-4}"
batch="${HAWK_BATCH:-256}"
microbatch="${HAWK_MICROBATCH:-256}"
range_particles="${HAWK_RANGE_PARTICLES:-0}"
current_share="${HAWK_CURRENT_SHARE:-0.60}"
br_share="${HAWK_BR_SHARE:-0.25}"
hof_share="${HAWK_HOF_SHARE:-0.10}"
br_weights="${HAWK_BR_WEIGHTS:-0.5,0.3,0.2}"
preflop_hands="${HAWK_PREFLOP_HANDS:-0}"
preflop_weight="${HAWK_PREFLOP_WEIGHT:-1.0}"
flop_weight="${HAWK_FLOP_WEIGHT:-1.0}"
reg_every="${HAWK_REG_EVERY:-3}"
entropy_floor="${HAWK_ENTROPY_FLOOR:-0.05}"
br="$work/br.pt"
reg="$work/reg.pt"
leader="${HAWK_LEADER:-$work/leader.pt}"
[[ -f $leader ]] || cp "$model" "$leader"
for i in $(seq "$start_cycle" "$cycles"); do
  rows="$work/rows/$i"; hold="$work/holdout/$i"; train="$work/train-$i"
  previous="$model"
  rm -rf "$rows" "$hold" "$train"
  echo "=== cycle $i collect $hands tournament roots; replay window $keep_iterations; epochs 1" >&2
  args=("$work/bin/hawk-collect" --python "$py" --model "$model" --a2 "$a2" \
    --out "$rows" --hands "$hands" --workers "$workers" --iteration "$i" --seed 424242 --device cuda \
    --api "$api" --run "$run_name")
  if [[ -f $br && -f $work/br-ready ]]; then args+=(--br "$br"); fi
  args+=(--br-dir "$work/br-pool" --br-limit 3)
  args+=(--current-share "$current_share" --br-share "$br_share" --hof-share "$hof_share" --br-weights "$br_weights")
  if (( range_particles > 0 )); then
    args+=(--range-particles "$range_particles" --rollouts 4 --runouts "$runouts")
  fi
  if [[ -n $hof ]]; then args+=(--hof-dir "$hof" --hof-limit 2); fi
  if [[ -n ${HAWK_CRITIC:-} && -f ${HAWK_CRITIC:-} ]]; then
    args+=(--critic "$HAWK_CRITIC" --critic-blend "${HAWK_CRITIC_BLEND:-0.35}")
  fi
  env CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 "${args[@]}"
  if (( preflop_hands > 0 )); then
    echo "=== cycle $i preflop roots $preflop_hands" >&2
    pre_args=("$work/bin/hawk-collect" --python "$py" --model "$model" --a2 "$a2" \
      --out "$rows/preflop" --hands "$preflop_hands" --workers "$workers" --iteration "$i" \
      --seed "$((424242 + 7919))" --device cuda --rollouts 4 --runouts "$runouts")
    pre_args+=(--br-dir "$work/br-pool" --br-limit 3)
    pre_args+=(--current-share "$current_share" --br-share "$br_share" --hof-share "$hof_share" --br-weights "$br_weights")
    if [[ -n $hof ]]; then pre_args+=(--hof-dir "$hof" --hof-limit 2); fi
    env CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 "${pre_args[@]}"
  fi
  echo "=== cycle $i collect fresh holdout" >&2
  curl -fsS -X POST "$api/api/v1/ingest/stage" -H 'Content-Type: application/json' \
    -d "{\"run\":\"$run_name\",\"iteration\":$i,\"stage\":\"holdout\",\"detail\":\"fresh holdout\",\"done\":0,\"total\":$hold_hands}" >/dev/null || true
  hold_args=(--python "$py" --model "$model" --a2 "$a2" --out "$hold" \
    --hands "$hold_hands" --workers "$hold_workers" --iteration "$i" --seed "$((424242 + i))" --device cuda)
  if (( range_particles > 0 )); then
    hold_args+=(--range-particles "$range_particles" --rollouts 4 --runouts "$runouts")
  fi
  env CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 "$work/bin/hawk-collect" "${hold_args[@]}"
  if (( (i - start_cycle) % reg_every == 0 )); then cp -f "$model" "$reg"; fi
  prev_arg=()
  if [[ -f "$work/train-$((i - 1))/model-1.pt" ]]; then
    prev_arg+=(--previous "$work/train-$((i - 1))/model-1.pt")
  fi
  if [[ -f "$work/train-$((i - 2))/model-1.pt" ]]; then
    prev_arg+=(--parent "$work/train-$((i - 2))/model-1.pt")
  fi
  echo "=== cycle $i mirror ascent (eta=$eta eta_reg=$eta_reg eta_step=$eta_step)" >&2
  # The reference fit trains on the current iteration's roots only, sampled
  # with replacement. Navigating the whole rows/ tree mixed in old iterations
  # through the quadratic age weights.
  env CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$py" -B -m neural_agent.vr.hawk_v2_train "$rows" "$model" "$train" \
      --holdout "$hold" --iteration "$i" --reservoir 5000000 --epochs "$epochs" \
      --lr "$lr" --lr-min "$lr_min" --lr-head "$lr_head" \
      --batch "$batch" --microbatch "$microbatch" --eta "$eta" --reg-reference "$reg" --eta-reg "$eta_reg" \
      --eta-step "$eta_step" --weight-decay 1e-5 \
      --entropy-beta 0.01 --entropy-threshold 0.1 --device cuda --api "$api" --run "$run_name" \
      --preflop-weight "$preflop_weight" --flop-weight "$flop_weight" \
      --adv-scale "${HAWK_ADV_SCALE:-0}" "${prev_arg[@]}" ${HAWK_AGGREGATE:+--aggregate}
  model="$work/train-$i/model-1.pt"
  entropy=$("$py" -B -c 'import json,sys; h=json.load(open(sys.argv[1])); print(h[-1].get("holdout",{}).get("entropy", ""))' "$train/history.json" 2>/dev/null || true)
  if [[ -n $entropy ]]; then
    if awk -v h="$entropy" -v f="$entropy_floor" 'BEGIN { exit !(h < f) }'; then
      eta=$(awk -v e="$eta" -v m="$eta_min" 'BEGIN { x=e*0.5; if (x < m) x=m; printf "%.6f", x }')
      echo "=== entropy $entropy < $entropy_floor; eta -> $eta" >&2
    else
      echo "=== holdout entropy $entropy" >&2
    fi
  fi
  echo "=== cycle $i package" >&2
  bundle="$bundle_dir/i$(printf '%05d' "$i")-pi"
  if [[ -e $bundle ]]; then mv "$bundle" "$bundle.bak-$(date +%s)"; fi
  "$py" -B -m neural_agent.vr.hawk_bundle "$model" "$bundle" \
    --run "$run_name" --iteration "$i"
  curl -fsS -X POST "$api/api/v1/ingest/model" -H 'Content-Type: application/json' \
    -d "{\"run\":\"$run_name\",\"iteration\":$i,\"role\":\"policy\",\"path\":\"$bundle_dir/i$(printf '%05d' "$i")-pi\",\"sha256\":\"$(sha256sum "$model" | cut -d' ' -f1)\",\"parameters\":0}" >/dev/null || true
  run_arena() {
    local name="$1"
    local first="$2"
    local second="$3"
    local composition="$4"
    local player_names="$5"
    local out="$work/arena-$i-$name.json"
    "$work/bin/hawk-arena" --python "$py" --players "$model,$first,$second" \
      --tournaments "$arena_count" --workers "$arena_workers" --json "$out" \
      --label "$name" --lineup "$composition" --names "$player_names" >/dev/null 2>&1 || true
    if [[ -f $out ]]; then
      "$py" -B -c 'import json,sys; p=sys.argv[1]; d=json.load(open(p)); d.update(run=sys.argv[2], iteration=int(sys.argv[3])); open(p,"w").write(json.dumps(d))' "$out" "$run_name" "$i"
      curl -fsS -X POST "$api/api/v1/ingest/arena" -H 'Content-Type: application/json' --data-binary "@$out" >/dev/null || true
    fi
  }
  echo "=== cycle $i arena" >&2
  arena_count="$arena_tournaments"
  if (( i % br_every == 0 )); then arena_count="$gate_arena_tournaments"; fi
  run_arena dynamic "$leader" "$previous" "current / leader / previous" "current,leader,previous"
  run_arena baseline "$a2" "$a2" "current / A2 / A2" "current,A2,A2"
  if [[ -f $br && -f $work/br-ready ]]; then
    run_arena br "$br" "$br" "current / BR / BR" "current,BR,BR"
  fi
  dynamic_result="$work/arena-$i-dynamic.json"
  if [[ -f $dynamic_result ]]; then
    if "$py" -B -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get("win_rate",0)>=0.5 else 1)' "$dynamic_result"; then
      cp "$model" "$leader"
    fi
  fi
  # Keep a bounded raw window; the trainer still owns its 5M reservoir.
  find "$work/rows" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' |
    awk -v keep="$i" -v span="$keep_iterations" '$1 ~ /^[0-9]+$/ && $1 < keep - span + 1' |
    while read -r old; do rm -rf "$work/rows/$old"; done
  find "$work/holdout" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' |
    awk -v keep="$i" -v span="$keep_iterations" '$1 ~ /^[0-9]+$/ && $1 < keep - span + 1' |
    while read -r old; do rm -rf "$work/holdout/$old"; done
  critic_every="${HAWK_CRITIC_EVERY:-0}"
  if (( critic_every > 0 && i % critic_every == 0 )); then
    echo "=== cycle $i critic fit from $model" >&2
    bash scripts/hawk-critic.sh "$py" "$work" "$model" "$i"
  fi
  if (( i % br_every == 0 )); then
    echo "=== cycle $i best response from $model" >&2
    bash scripts/hawk-br.sh "$py" "$work" "$model" "$i" "${HAWK_BR_HANDS:-5000}"
    if [[ -f $work/br-ready && -f $br ]]; then
      echo "=== cycle $i BR arena" >&2
      run_arena br "$br" "$br" "current / BR / BR" "current,BR,BR"
    fi
  fi
  curl -fsS -X POST "$api/api/v1/ingest/stage" -H 'Content-Type: application/json' \
    -d "{\"run\":\"$run_name\",\"iteration\":$i,\"stage\":\"complete\",\"detail\":\"Hawk iteration complete\",\"done\":$hands,\"total\":$hands}" >/dev/null || true
done
echo "Hawk V2 cycles complete: $model"
