#!/usr/bin/env bash
# Fit the Hawk advantage critic on the current replay corpus.
#
# The critic regresses the centered advantage stored in every collected row.
# hawk-v2-loop.sh blends it into new targets when HAWK_CRITIC points at the
# exported checkpoint, which cuts the variance of the rollout estimate.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
py="$1"; work="$2"; model="$3"; iteration="$4"
[[ $py = /* && -x $py && $work = /* && -f $model ]] || {
  echo "usage: $0 /abs/python /abs/workdir /abs/model.pt iteration" >&2
  exit 2
}
mkdir -p "$work/critic"
env CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$py" -B -m neural_agent.vr.hawk_critic_train "$work/rows" "$work/critic/critic.pt" \
    --holdout "$work/holdout/$iteration" --init "$model" \
    --epochs "${HAWK_CRITIC_EPOCHS:-2}" --batch "${HAWK_CRITIC_BATCH:-512}" \
    --reservoir "${HAWK_CRITIC_RESERVOIR:-1500000}" --device cuda
