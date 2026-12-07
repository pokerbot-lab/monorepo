#!/usr/bin/env bash
# One offline pooled Pi. Invoke from a checkout on the coordinator host.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
usage() { echo "usage: $0 [--wait] /absolute/path/to/python /absolute/work/dir"; }
wait_for_commit=0
if [[ ${1:-} == --wait ]]; then wait_for_commit=1; shift; fi
[[ $# == 2 && $1 == /* && -x $1 && $2 == /* ]] || { usage >&2; exit 2; }
py=$1
run=vr-spin3x4-league-v17-20261204
work="$2/$run/i00200-pi"
archive="${POKERLAB_PLAYGROUND_VR_ARCHIVE:-$HOME/.local/share/pokerlab/playground-vr}"
bundle="$archive/$run/i00200-pi"
microbatch="${PI_MICROBATCH:-1024}"
mkdir -p "$work"
exec 9>"$work/lock"
flock -n 9 || { echo "I200 Pi job already running in $work" >&2; exit 1; }
cpu=(env -i HOME="$HOME" PATH="$PATH" CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "$py" -B)
corpus="$work/corpus"
manifest="$corpus/manifest.json"
checkpoint="$work/pi-checkpoint.pt"
if [[ ! -f $manifest ]]; then
    if ((wait_for_commit)); then
        while :; do
            committed=$(curl --noproxy '*' -fsS --max-time 8 http://127.0.0.1:8806/status |
                "$py" -B -c 'import json,sys;s=json.load(sys.stdin);assert s["run"]==sys.argv[1];print(s["committed"])' "$run")
            (( committed >= 200 )) && break
            sleep 60
        done
    fi
    go build -o "$work/vr-pi-snapshot" ./cmd/vr-pi-snapshot
    (
        set -a; . "${PI_COORDINATOR_ENV:-$HOME/.local/state/pokerlab-vr/coordinator.env}"; set +a
        exec "$work/vr-pi-snapshot" -run "$run" -iteration 200 -out "$corpus"
    )
fi
seed=$("${cpu[@]}" -c '
import json,sys
m=json.load(open(sys.argv[1])); assert (m["format"],m["run"],m["iteration"])==("vr-pi-corpus-v1",sys.argv[2],200)
print(m["seed"])' "$manifest" "$run")
if [[ ! -d $bundle ]]; then
    resume=()
    [[ ! -f $checkpoint ]] || resume=(--resume)
    nice -n 10 "${cpu[@]}" -m neural_agent.vr.pi_fit "$manifest" "$checkpoint" \
        --pool-learners --one-pass --loss ce --microbatch "$microbatch" \
        --seed "$seed" --batch 2048 --threads 2 "${resume[@]}"
fi
nice -n 10 "${cpu[@]}" -m neural_agent.vr.pi_release export "$manifest" "$checkpoint" "$bundle" \
    --run "$run" --iteration 200
echo "Released pooled Pi: $bundle"
