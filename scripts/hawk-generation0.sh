#!/usr/bin/env bash
set -euo pipefail
umask 077
root="$HOME/.local/state/hawk-v2"
dest="$root/v26/generation-0"
mkdir -p "$root/v26"
[[ ! -e "$dest" ]]
tmp=$(mktemp -d "$root/v26/.archive-XXXXXX")
trap 'rm -rf "$tmp"' EXIT
freeze() {
  install -m 400 "$2" "$tmp/$1.pt"
  printf '%s  %s.pt\n' "$3" "$1" >> "$tmp/SHA256SUMS"
  printf '%s\t%s\n' "$1" "$2" >> "$tmp/sources.tsv"
}
run="$root/v25/run-1"
freeze Main0 "$HOME/.local/share/pokerlab/playground-vr/vr-spin3x4-league-v17-20261204/i00236-a2/model.pt" fe6630504870745bda96bee143a6d1716828a957708186186dbdab6c75206f0e
freeze BR0 "$run/round-3/train/model.pt" 006f7895e85ffbb5b02a64ffc15b33a9e6ed75286ee442d0d5cf68cbb52a48e8
freeze R2 "$run/round-2/train/model.pt" bca8d5ce831f5a11fbdb03a623f6ad316669bd3ba64b6ae4230fe8f003e1cb8f
freeze R1 "$run/round-1/train/model.pt" ffcaa73bf958c4bc149331df5831560881205bb2cc5d165fd4f2f146430ce6cd
freeze BR87 "$root/v24/br-pool/br-ready-87.pt" 3ed95010ce6370848ba80fa0957c32191e8f2e0ccce2333d438610d49fecd6d6
freeze full97 "$root/v24/train-97-wide/model-2.pt" f8a19042bd83d16e6d1ce22071aa415fa10e0beb68cf95e6e7e546aee38d4bde
freeze train40 "$root/v24/train-40/model-1.pt" bab2824758a915c8936d79e71b85e0878f44de35e2f4fc3de3a0a40fc2b2ab33
(cd "$tmp" && sha256sum -c SHA256SUMS)
chmod 400 "$tmp"/{SHA256SUMS,sources.tsv}
mv -T "$tmp" "$dest"
chmod 500 "$dest"
