#!/usr/bin/env bash
# V25 from the immutable BR_87 champion. Keep WTA and promotion seeds disjoint.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
py="$PWD/.venv-cuda/bin/python"
work="${1:-$HOME/.local/state/hawk-v2/v25}"
orig="$HOME/.local/state/hawk-v2/v24/br-pool/br-ready-87.pt"
a2="$HOME/.local/share/pokerlab/playground-vr/vr-spin3x4-league-v17-20261204/i00236-a2/model.pt"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [[ -z ${HAWK_POOL_SOCKET:-} ]]; then
  mkdir -p "$work"
  exec 9>"$work/runner.lock"
  flock -n 9 || exit 1
  [[ ! -e $work/initial.pt && ! -S $work/hawk.sock ]] || { echo "use a fresh directory and an idle daemon"; exit 1; }
  go build -o "$work/hawk-arena" ./cmd/hawk-arena
  go build -o "$work/hawk-collect" ./cmd/hawk-collect
  exec bash scripts/hawk-pool-run.sh "$py" "$work" -- bash scripts/hawk-v25.sh "$work"
fi
echo "=== $(date -Is) V25 start"
printf '%s  %s\n' 3ed95010ce6370848ba80fa0957c32191e8f2e0ccce2333d438610d49fecd6d6 "$orig" \
  fe6630504870745bda96bee143a6d1716828a957708186186dbdab6c75206f0e "$a2" | sha256sum -c -
bank="$work/BR87-bounds.jsonl"
net="$work/wta-net-v3.json"
if [[ ! -s $net ]]; then
  "$work/hawk-arena" --python "$py" --challenger "$orig" --opponent "$a2" --paired --seed 25001 \
    --workers 512 --tournaments 98304 --record-boundaries "$bank" --json "$work/BR87-three.json" > "$work/bank.log" 2>&1
  "$py" -B -m neural_agent.vr.hawk_wta_train "$bank" "$work/wta-table-v3.json" --net-out "$net" > "$work/wta.log" 2>&1
fi
sha256sum "$net" "$bank" "$work/hawk-arena" "$work/hawk-collect" > "$work/inputs.sha256"
leader="$work/initial.pt"
"$py" -B -m neural_agent.vr.hawk_v25 "$orig" "$leader" --probes "$HOME/.local/state/hawk-v2/v24/holdout/97"
measure() {
  local model="$1" tag="$2" mode offset=0
  local -a args
  for mode in three hu equal inherited; do
    args=()
    case $mode in
      hu) args+=(--heads-up) ;;
      equal) args+=(--heads-up --equal-hu) ;;
      inherited) args+=(--heads-up --inherited-hu "$bank") ;;
    esac
    echo "=== $(date -Is) round=$round $tag $mode"
    "$work/hawk-arena" --python "$py" --challenger "$model" --opponent "$a2" \
      --workers 512 --tournaments 98304 --paired --seed "$((1000000*round+offset))" \
      --label "$tag-$mode" --json "$dir/$tag-$mode.json" "${args[@]}" 2>"$dir/$tag-$mode.log"
    offset=$((offset+100000))
  done
}
for round in 1 2 3; do
  dir="$work/round-$round"
  mkdir "$dir"
  sha256sum "$leader" > "$dir/parent.sha256"
  echo "=== $(date -Is) round=$round collect parent=$leader"
  "$work/hawk-collect" --python "$py" --model "$leader" --a2 "$a2" --opponents v2 \
    --decision-roots 80000 --range-particles 32 --runouts 24 --river-depth 6 \
    --wta-net "$net" --workers 512 --out "$dir/rows" --seed "$((250100+round))" \
    2>"$dir/collect.log"
  echo "=== $(date -Is) round=$round fit"
  "$py" -B -m neural_agent.vr.hawk_v25 "$leader" "$dir/train" --rows "$dir/rows" \
    --roots 80000 --steps 2400 --batch 192 --anchor-batch 64 --anchor 0.01 --seed "$((251000+round))"
  candidate="$dir/train/model.pt"
  sha256sum "$candidate" > "$dir/candidate.sha256"
  measure "$candidate" candidate
  measure "$leader" leader
  "$py" -B -m neural_agent.vr.hawk_v25_gate "$dir"
  if "$py" -B -c 'import json,sys;sys.exit(not json.load(open(sys.argv[1]))["promote"])' "$dir/gate.json"; then
    leader="$candidate"
  fi
  printf '%s\n' "$leader" > "$dir/champion.txt"
done
echo "=== $(date -Is) done champion=$leader"
