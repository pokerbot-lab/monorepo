#!/usr/bin/env bash
# Run any Hawk command with every model served by one daemon process.
#
# Ad-hoc collection and arena runs used to spawn one policy server per model
# (current, A2, three BR, two Hall of Fame, critic): seven interpreters and
# seven CUDA contexts. This wrapper starts the shared daemon and exports
# HAWK_POOL_SOCKET, which hawk-collect and hawk-arena already honour.
#
#   scripts/hawk-pool-run.sh /abs/python /abs/workdir -- hawk-collect ...
set -euo pipefail
cd "$(dirname "$0")/.."
py="$1"; work="$2"; shift 2
[[ $1 == "--" ]] && shift
[[ $py = /* && -x $py && $work = /* ]] || {
  echo "usage: $0 /abs/python /abs/workdir -- command ..." >&2
  exit 2
}
socket="$work/hawk.sock"
rm -f "$socket"
"$py" -B -m neural_agent.vr.hawk_daemon --socket "$socket" --device "${HAWK_POOL_DEVICE:-cuda}" \
  --models "${HAWK_POOL_MODELS:-16}" > "$work/daemon-run.log" 2>&1 &
daemon=$!
trap 'kill $daemon 2>/dev/null || true' EXIT
for _ in $(seq 1 120); do
  [[ -S $socket ]] && break
  sleep 1
done
[[ -S $socket ]] || { echo "hawk-daemon did not start; see $work/daemon-run.log" >&2; exit 1; }
# Bound the collector's resident set: the Go heap is small but RSS can grow far
# beyond it under heavy concurrency.
export GOMEMLIMIT="${GOMEMLIMIT:-6GiB}"
export GOGC="${GOGC:-50}"
HAWK_POOL_SOCKET="$socket" "$@"
