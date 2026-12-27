#!/usr/bin/env bash
# Re-time latency with repeats (the first extras pass timed each setting once and was noisy).
# Run on the GPU machine after rerun_extras.sh, with HF_TOKEN and HF_REPO set:
#   bash early_exit_probe/rerun_latency.sh 2>&1 | tee latency.log
# For each run in LATENCY_RUNS: record the GPU power state, run latency_batched.py --repeats, write
# run_info_latency.json (git commit of this code), then re-upload the run folder and verify it on the Hub.
# The earlier single-pass file is kept as latency_batched_single_pass.json. Resumable: finished stages skip.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${HF_REPO:?set HF_REPO}"; : "${HF_TOKEN:?set HF_TOKEN}"
export EARLY_EXIT_IMAGE_SIZE=336   # must match training (latency_batched.py checks pool_manifest.json)
export PYTHONUNBUFFERED=1
PY=${PY:-python}
REPEATS=${REPEATS:-3}
LATENCY_RUNS=${LATENCY_RUNS:-"2b_none_s26091615 8b_none_s26091615"}
OUT_ROOT=${OUT_ROOT:-early_exit_probe/outputs/reruns}
REPO_PREFIX=${REPO_PREFIX:-runs}
STATE=$OUT_ROOT/.state

stage() {  # same contract as rerun_all.sh
  local run=$1 name=$2; shift 2
  local mark=$STATE/$run/$name.done
  if [ -f "$mark" ]; then echo "[latency] $run: $name already done"; return 0; fi
  echo "[latency] $(date -u +%FT%TZ) $run: $name"
  local log=$OUT_ROOT/$run/logs/$name.log
  [ "$name" = upload_latency ] && log=$STATE/$run/upload_latency.log
  mkdir -p "$(dirname "$log")" "$STATE/$run"
  local t0=$SECONDS
  "$@" 2>&1 | tee -a "$log"
  echo $((SECONDS - t0)) >> "$STATE/$run/$name.seconds"
  touch "$mark"
}

echo "[latency] GPU power and clocks before starting:"
nvidia-smi --query-gpu=name,power.draw,power.limit,enforced.power.limit,power.max_limit,clocks.sm,clocks.max.sm,temperature.gpu \
  --format=csv || true

for run in $LATENCY_RUNS; do
  dir=$OUT_ROOT/$run
  [ -f "$STATE/$run/upload.done" ] || { echo "[latency] $run: main queue not finished"; exit 1; }
  ck=$dir/$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['final_checkpoint'])" "$dir/train_done.json")
  pol=(margin agreement); case $run in *no_agreement*) pol=(margin);; esac
  stage "$run" latency_r$REPEATS $PY -m early_exit_probe.latency_batched --checkpoint "$ck" --policies "${pol[@]}" \
      --repeats "$REPEATS"
  stage "$run" run_info_latency $PY -m early_exit_probe.rerun_tools run_info --run_dir "$dir" \
      --out run_info_latency.json --settings stage=latency_repeats repeats="$REPEATS"
  stage "$run" upload_latency $PY -m early_exit_probe.rerun_tools upload --repo "$HF_REPO" --run_dir "$dir" \
      --path_in_repo "$REPO_PREFIX/$run"
  echo "[latency] $(date -u +%FT%TZ) $run: re-timed and verified on the Hub"
done
echo "[latency] ALL LATENCY DONE"
