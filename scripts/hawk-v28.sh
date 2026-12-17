#!/usr/bin/env bash
# Queue one Main-only run after V27 has released the training daemon.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
root="$HOME/.local/state/hawk-v2"
src="$root/v27/main-2"
old="$root/v27/generation-1"
dest="$root/v28/generation-2"
w="$root/v28/main-3"
py="$PWD/.venv-cuda/bin/python"
[[ -z ${HAWK_POOL_SOCKET:-} && -f "$src/run.lock" ]]
mkdir -p "$root/v28"
exec 8>>"$root/v28/generation.lock"
flock -n 8
[[ ! -e "$w" && ! -e "$dest" ]]
echo "Waiting for BR2 assessment and V27 shutdown"
exec 7<"$src/run.lock"
flock 7
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HAWK_POOL_MODELS=12 GOMEMLIMIT=5GiB GOGC=50
(cd "$old" && sha256sum -c SHA256SUMS)
sha256sum -c "$src/inputs.sha256" "$src/Main2.sha256"
cmp "$src/rules.json" config/spin3x4-live.json
br=$("$py" -B - "$src" <<'PY'
import json, sys
from pathlib import Path
from neural_agent.vr.hawk_v28 import accepted_response
print(accepted_response(Path(sys.argv[1])))
PY
)
names=(Main2)
if [[ $br == BR2 ]]; then
  sha256sum -c "$src/BR2.sha256"
  names+=(BR2)
else
  [[ $br == BR1 ]]
fi
tmp=$(mktemp -d "$root/v28/.archive-XXXXXX")
trap 'rm -rf "$tmp"' EXIT
install -m 400 "$old"/*.pt "$tmp/"
cat "$old/SHA256SUMS" > "$tmp/SHA256SUMS"
cat "$old/sources.tsv" > "$tmp/sources.tsv"
for name in "${names[@]}"; do
  install -m 400 "$src/$name.pt" "$tmp/$name.pt"
  awk -v file="$name.pt" '{print $1 "  " file}' "$src/$name.sha256" >> "$tmp/SHA256SUMS"
  printf '%s\t%s\n' "$name" "$src/$name.pt" >> "$tmp/sources.tsv"
done
(cd "$tmp" && sha256sum -c SHA256SUMS)
chmod 400 "$tmp"/{sources.tsv,SHA256SUMS}
go build -o "$root/v28/hawk-collect" ./cmd/hawk-collect
go build -o "$root/v28/hawk-arena" ./cmd/hawk-arena
mv -T "$tmp" "$dest"
chmod 500 "$dest"
trap - EXIT
mkdir "$w"
exec 9>>"$w/run.lock"
flock -n 9
exec 7<&-
mkdir "$w/pool"
mv "$root/v28"/{hawk-collect,hawk-arena} "$w/"
install -m 400 "$src/rules.json" "$w/rules.json"
sha256sum "$w/rules.json" "$w/hawk-collect" "$w/hawk-arena" > "$w/inputs.sha256"
exec bash scripts/hawk-pool-run.sh "$py" "$w/pool" -- "$py" -Bu -m neural_agent.vr.hawk_v28 "$w" "$br" >"$w/run.log" 2>&1
