#!/usr/bin/env bash
# Freeze the accepted V26 pair and all seven older opponents before learning.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
root=$HOME/.local/state/hawk-v2
src=$root/v26/main-1
old=$root/v26/generation-0
dest=$root/v27/generation-1
w=$root/v27/main-2
[[ -z ${HAWK_POOL_SOCKET:-} ]]
mkdir -p "$root/v27"
exec 8>>"$root/v27/generation.lock"
flock -n 8
[[ ! -e "$w" ]]
(cd "$old" && sha256sum -c SHA256SUMS)
sha256sum -c "$src/Main1.sha256" "$src/BR1.sha256"
if [[ ! -e "$dest" ]]; then
  tmp=$(mktemp -d "$root/v27/.archive-XXXXXX")
  trap 'rm -rf "$tmp"' EXIT
  install -m 400 "$old"/*.pt "$src/Main1.pt" "$src/BR1.pt" "$tmp/"
  cat "$old/SHA256SUMS" > "$tmp/SHA256SUMS"
  cat "$old/sources.tsv" > "$tmp/sources.tsv"
  for name in Main1 BR1; do
    awk -v file="$name.pt" '{print $1 "  " file}' "$src/$name.sha256" >> "$tmp/SHA256SUMS"
    printf '%s\t%s\n' "$name" "$src/$name.pt" >> "$tmp/sources.tsv"
  done
  (cd "$tmp" && sha256sum -c SHA256SUMS)
  chmod 400 "$tmp"/{sources.tsv,SHA256SUMS}
  mv -T "$tmp" "$dest"
  chmod 500 "$dest"
  trap - EXIT
fi
(cd "$dest" && sha256sum -c SHA256SUMS)
mkdir "$w"
exec bash scripts/hawk-v26.sh "$w" 1 > "$w/run.log" 2>&1
