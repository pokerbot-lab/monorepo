#!/usr/bin/env bash
# One idempotent CPU evaluation milestone. Invoke periodically while its
# training generation is pending. Run from the deployed runtime root.
set -euo pipefail
umask 077
[[ $# == 7 ]] || { echo "usage: $0 RUN K OFFSET BIN PYTHON ARCHIVE REPORTS" >&2; exit 2; }
run=$1 k=$2 delta=$3 bin=$4 py=$5 archive=$6 out=$7
[[ $k =~ ^[1-9][0-9]*$ && $delta =~ ^(0|1|5|10)$ ]]
t=$((k+delta))
mkdir -p "$out"
donefile="$out/I$t.done"
finished() {
    if [[ -n ${CHECK_TIMER:-} ]]; then systemctl --user stop --no-block "$CHECK_TIMER"; fi
}
if [[ -e $donefile ]]; then finished; exit 0; fi
exec 9>"$out/I$t.lock"
flock -n 9 || exit 0
committed=$(curl --noproxy '*' -fsS --max-time 4 http://127.0.0.1:8806/status |
    "$py" -B -c 'import json,sys;s=json.load(sys.stdin);assert s["run"]==sys.argv[1];print(s["committed"])' "$run")
(( committed >= t )) || exit 0
emit() {
    local file=$1; shift
    [[ ! -s $file ]] || return 0
    "$@" > "$file.partial"
    mv "$file.partial" "$file"
}
pair() { printf '%s/%s/i%05d-a%d' "$archive" "$run" "$1" "$2"; }
if (( delta != 1 )); then
    for agent in 1 2 3; do
        "$bin" export-heads --run "$run" --agent "$agent" --iteration "$t" --out "$archive" --python "$py"
    done
fi
if (( delta != 0 )); then
    emit "$out/I$t-holdout.json" "$bin" holdout-league --run "$run" --iteration "$t" \
        --attempts 4096 --threads 2 --roots 128 --seed 20261224 --python "$py"
fi
if (( delta == 5 || delta == 10 )); then
    blocks=256
    (( delta != 10 )) || blocks=1024
    for agent in 1 2 3; do
        refs=()
        if [[ ${CHECK_PROFILE:-} == hand_features_v1 ]]; then
            emit "$out/I$t-A$agent-rivers.json" env -i HOME="$HOME" PATH="$PATH" CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 \
                "$py" -B -m neural_agent.vr.river_probe "$(pair "$k" "$agent")" "$(pair "$t" "$agent")"
            refs+=("$k")
        else
        # A3's I117 was retired before this evaluation. Never substitute a
        # different opponent under the I117 label; use the pre-change pair.
        if (( agent <= 2 )) || [[ -f $(pair 117 "$agent")/manifest.json ]]; then refs+=(117); fi
        if (( delta == 10 || ${#refs[@]} == 0 )); then refs+=("$k"); fi
        fi
        for ref in "${refs[@]}"; do
            emit "$out/I$t-A$agent-vs-I$ref.json" "$bin" compare-bundles \
                --bundle "$(pair "$t" "$agent")" --bundle "$(pair "$ref" "$agent")" \
                --bundle "$archive/vr-spin3x4-fresh-v14-20261203/i00122" \
                --blocks "$blocks" --roots 128 --threads 2 --seed 20261225 --python "$py"
        done
    done
fi
touch "$donefile"
finished
