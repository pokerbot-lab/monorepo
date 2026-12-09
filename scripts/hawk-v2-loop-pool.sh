#!/usr/bin/env bash
# Run the Hawk loop with every model served by one hawk-daemon process.
#
# Without this wrapper each model path spawns its own Python interpreter and
# CUDA context (~700 MB RSS each); a cycle with current, A2, three BR, two Hall
# of Fame and the critic cost about 5.6 GB. The daemon keeps one interpreter
# and one context, caches models by path and runs the fits in-process, so the
# weights never leave the process between collection and training.
set -euo pipefail
cd "$(dirname "$0")/.."
py="$1"; work="$2"; cycles="${3:-10}"
[[ $py = /* && -x $py && $work = /* ]] || {
  echo "usage: $0 /abs/python /abs/workdir [cycles]" >&2
  exit 2
}
mkdir -p "$work"
socket="$work/hawk.sock"
rm -f "$socket"
"$py" -B -m neural_agent.vr.hawk_daemon --socket "$socket" --device "${HAWK_POOL_DEVICE:-cuda}" \
  --models "${HAWK_POOL_MODELS:-16}" > "$work/daemon.log" 2>&1 &
daemon=$!
trap 'kill $daemon 2>/dev/null || true' EXIT
for _ in $(seq 1 60); do
  [[ -S $socket ]] && break
  sleep 1
done
[[ -S $socket ]] || { echo "hawk-daemon did not start; see $work/daemon.log" >&2; exit 1; }
echo "hawk-daemon pid=$daemon socket=$socket" >&2
# Targets are stored raw; the critic is mixed in memory by the trainer.
if [[ -n ${HAWK_CRITIC:-} ]]; then export HAWK_TRAIN_CRITIC="${HAWK_TRAIN_CRITIC:-1}"; fi
HAWK_POOL_SOCKET="$socket" bash scripts/hawk-v2-loop.sh "$py" "$work" "$cycles"
