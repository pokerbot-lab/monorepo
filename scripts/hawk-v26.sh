#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
root=$HOME/.local/state/hawk-v2
g=$root/v26/generation-0
w=${1:-$root/v26/main-1}
generation=${2:-0}
rules=config/spin3x4-vr.json
base=260000
archive=(full97 train40 R2 BR87 R1)
if [[ $generation == 1 ]]; then
  g=$root/v27/generation-1
  rules=config/spin3x4-live.json
  base=270000
  archive=(Main0 BR0 "${archive[@]}")
elif [[ $generation != 0 ]]; then
  exit 2
fi
next=$((generation+1))
py=$PWD/.venv-cuda/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
init=$root/v25/run-1/initial.pt
if [[ -z ${HAWK_POOL_SOCKET:-} ]]; then
  mkdir -p "$w"
  exec 9>"$w/run.lock"
  flock -n 9
  [[ ! -d "$w/distill" && ! -f "$w/teacher.jsonl.part" ]]
  mkdir "$w/pool"
  (cd "$g" && sha256sum -c SHA256SUMS)
  if [[ $generation == 0 ]]; then
    printf '13900c6551e02af8d346b1af9e0dae590e764e665ba51f0f7bc0c21ccdfe033b  %s\n' "$init" | sha256sum -c -
  fi
  install -m 400 "$rules" "$w/rules.json"
  go build -o "$w/hawk-collect" ./cmd/hawk-collect
  go build -o "$w/hawk-arena" ./cmd/hawk-arena
  sha256sum "$w/rules.json" "$w/hawk-collect" "$w/hawk-arena" > "$w/inputs.sha256"
  exec bash scripts/hawk-pool-run.sh "$py" "$w/pool" -- bash scripts/hawk-v26.sh "$w" "$generation"
fi
rules=$w/rules.json
main=$g/Main$generation.pt
br=$g/BR$generation.pt
pool=(--population "$g" --population-generation "$generation")
log() { echo "=== $(date -Is) $*"; }
bootstrap() {
  log "teacher=$1 target=$2"
  "$w/hawk-collect" --python "$py" --model "$1" --a2 "$2" "${pool[@]}" \
    --rules "$rules" --bootstrap-tours 98304 --workers 512 --seed "$3" --out "$4" 2>"$4.log"
}
wta() {
  "$py" -B -m neural_agent.vr.hawk_wta_train "$1" "$2/table.json" --net-out "$2/wta.json"
}
fit() {
  local dir=$1 source=$2 target=$3 seed=$4
  mkdir "$dir"
  sha256sum "$source" "$target" > "$dir/parent.sha256"
  log "collect $dir"
  "$w/hawk-collect" --python "$py" --model "$source" --a2 "$target" "${pool[@]}" \
    --rules "$rules" --decision-roots 80000 --range-particles 32 --runouts 24 --river-depth 6 \
    --wta-net "$net" --workers 512 --out "$dir/rows" --seed "$seed" 2>"$dir/collect.log"
  log "fit $dir"
  "$py" -B -m neural_agent.vr.hawk_v25 "$source" "$dir/train" --rows "$dir/rows" \
    --roots 80000 --steps 2400 --batch 192 --anchor-batch 64 --anchor 0.01 --seed "$((seed+100))"
  sha256sum "$dir/train/model.pt" > "$dir/candidate.sha256"
}
arena() {
  local file=$1 seed=$2 mode=$3
  local -a args=()
  if [[ $mode == hu ]]; then args+=(--heads-up); fi
  log "$file"
  "$w/hawk-arena" --python "$py" --players "$4,$5,$6" --workers 512 --paired --tournaments 98304 \
    --rules "$rules" --seed "$seed" "${args[@]}" --json "$file.json" --label "${file##*/}" 2>"$file.log"
}
if [[ ! -f "$w/teacher.jsonl" ]]; then bootstrap "$main" "$main" "$((base+1))" "$w/teacher.jsonl"; fi
student=$main
if [[ $generation == 0 ]]; then
  log "distill Main0"
  "$py" -B -m neural_agent.vr.hawk_imitate "$w/teacher.jsonl" "$init" "$w/distill"
  student=$w/distill/model.pt
fi
wta "$w/teacher.jsonl" "$w"
net=$w/wta.json
for i in 1 2 3; do
  fit "$w/round-$i" "$student" "$main" "$((base+10+i))"
  student=$w/round-$i/train/model.pt
done
evaldir=$w/assessment
mkdir "$evaldir"
seed=$((base*100))
for name in Main"$generation" BR"$generation" "${archive[@]}" mixed; do
  a=$g/$name.pt
  b=$a
  modes=(three hu)
  if [[ $name == mixed ]]; then a=$br; b=$main; modes=(three); fi
  for mode in "${modes[@]}"; do
    seed=$((seed+100000))
    arena "$evaldir/parent-$name-$mode" "$seed" "$mode" "$main" "$a" "$b"
    arena "$evaldir/student-$name-$mode" "$seed" "$mode" "$student" "$a" "$b"
  done
done
"$py" -B -m neural_agent.vr.hawk_population_gate "$evaldir" "$generation" || {
  status=$?
  if [[ $status == 3 ]]; then log "Main$generation retained"; exit 0; fi
  exit "$status"
}
sha256sum -c "$w/inputs.sha256"
(cd "$g" && sha256sum -c SHA256SUMS)
install -m 400 "$student" "$w/Main$next.pt"
sha256sum "$w/Main$next.pt" > "$w/Main$next.sha256"
log "Main$next passed population gate; fitting BR$next"
pool=(--opponents v2)
target=$w/Main$next.pt
response_dir=$w/br-$next
mkdir "$response_dir"
bootstrap "$br" "$target" "$((base+1001))" "$response_dir/teacher.jsonl"
wta "$response_dir/teacher.jsonl" "$response_dir"
net=$response_dir/wta.json
response=$br
for i in 1 2 3; do
  fit "$response_dir/round-$i" "$response" "$target" "$((base+1010+i))"
  response=$response_dir/round-$i/train/model.pt
done
for mode in three hu; do
  seed=$((seed+100000))
  arena "$response_dir/BR$generation-$mode" "$seed" "$mode" "$br" "$target" "$target"
  arena "$response_dir/BR$next-$mode" "$seed" "$mode" "$response" "$target" "$target"
done
"$py" -B - "$response_dir" "$generation" "$next" <<'PY'
import json, sys
from pathlib import Path
from neural_agent.vr.hawk_v25_gate import compare
root = Path(sys.argv[1])
scores = {m: compare(*(json.loads((root/f"{tag}-{m}.json").read_text())
                       for tag in ("BR"+sys.argv[2], "BR"+sys.argv[3]))) for m in ("hu", "three")}
report = dict(promote=all(x["ci95_pp"][0] > 0 for x in scores.values()), arenas=scores)
(root/"gate.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report))
PY
if ! "$py" -B -c 'import json,sys;sys.exit(not json.load(open(sys.argv[1]))["promote"])' "$response_dir/gate.json"; then
  log "BR$next not confirmed; keeping BR$generation and all candidates"
  exit 0
fi
sha256sum -c "$w/inputs.sha256" "$w/Main$next.sha256"
install -m 400 "$response" "$w/BR$next.pt"
sha256sum "$w/BR$next.pt" > "$w/BR$next.sha256"
(cd "$g" && sha256sum -c SHA256SUMS)
log "generation $next complete"
