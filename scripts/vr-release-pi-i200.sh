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
microbatch="${PI_MICROBATCH:-512}"
epochs="${PI_EPOCHS:-1}"
device="${PI_DEVICE:-cuda}"
metrics_port="${PI_METRICS_PORT:-8810}"
mkdir -p "$work"
exec 9>"$work/lock"
flock -n 9 || { echo "I200 Pi job already running in $work" >&2; exit 1; }
cpu=(env -i HOME="$HOME" PATH="$PATH" CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "$py" -B)
train=(env -i HOME="$HOME" PATH="$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "$py" -B)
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
current=0
if [[ -f $checkpoint ]]; then
    current=$("${cpu[@]}" -c '
import sys,torch
s=torch.load(sys.argv[1],map_location="cpu",weights_only=True)
print(s["epoch"] if s.get("step_in_epoch")==s.get("steps_per_epoch") else s["epoch"]-1)' "$checkpoint")
fi
if (( current < epochs )); then
    resume=()
    (( current == 0 )) || resume=(--resume)
    nice -n 10 "${train[@]}" -m neural_agent.vr.pi_fit "$manifest" "$checkpoint" \
        --pool-learners --one-pass --loss ce --microbatch "$microbatch" --epochs "$epochs" \
        --device "$device" --metrics-port "$metrics_port" \
        --seed "$seed" --batch 2048 --threads 2 "${resume[@]}"
fi
epoch=$("${cpu[@]}" -c '
import sys,torch
s=torch.load(sys.argv[1],map_location="cpu",weights_only=True);print(s["epoch"])' "$checkpoint")
bundle_epoch="$archive/$run/i00200-pi-e$epoch"
latest="$archive/$run/i00200-pi"
nice -n 10 "${cpu[@]}" -m neural_agent.vr.pi_release export "$manifest" "$checkpoint" "$bundle_epoch" \
    --run "$run" --iteration 200
rm -rf "$latest"
cp -a "$bundle_epoch" "$latest"
echo "Released pooled Pi epoch $epoch: $bundle_epoch (latest: $latest)"
