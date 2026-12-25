#!/usr/bin/env bash
# Resumable rerun of the Goldilocks experiments (5-domain pool, 1,000 eval rows per set):
#   2B main x 3 seeds -> 2B no_agreement -> 8B main
# Each run: train -> per-question dump -> routing baselines -> run_info -> upload to a PRIVATE
# Hugging Face repo -> verify every file's hash on the Hub. A finished stage is never redone, so
# after a crash or a lost instance just run the same command again. Training itself also resumes
# from its last resume state (every 32 updates).
#
# Required environment (never printed): HF_TOKEN (write access; account accepted ImageNet terms)
#                                       HF_REPO  e.g. your-name/goldilocks-early-exit-reruns
# Optional: ENV_FILE (file of KEY=VALUE lines to source, e.g. /workspace/.env), PY (python),
#   RUNS ("model:ablation:seed ..."), OUT_ROOT, LIMIT (eval rows per set), MAX_ROWS (truncate the
#   training pool), SHA_SPLIT (calibration rows per set), DATASETS (eval sets), REPO_PREFIX (runs).
#   Smoke-test knobs (smoke_test.sh sets them): MAX_ROWS_MODE, RESUME_EVERY, SMOKE_CRASH_AFTER.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(dirname "$HERE")
cd "$REPO"
if [ -n "${ENV_FILE:-}" ]; then
  [ -f "$ENV_FILE" ] || { echo "[rerun] ENV_FILE $ENV_FILE not found"; exit 1; }
  set -a; . "$ENV_FILE"; set +a
fi
: "${HF_TOKEN:?set HF_TOKEN (not printed)}"
: "${HF_REPO:?set HF_REPO, e.g. your-name/goldilocks-early-exit-reruns}"
export EARLY_EXIT_IMAGE_SIZE=336   # training and evaluation must match (diagnose_routing checks)
export PYTHONUNBUFFERED=1
PY=${PY:-python}
RUNS=${RUNS:-"2b:none:26091615 2b:none:26091616 2b:none:26091617 2b:no_agreement:26091615 8b:none:26091615"}
OUT_ROOT=${OUT_ROOT:-early_exit_probe/outputs/reruns}
LIMIT=${LIMIT:-1000}
SHA_SPLIT=${SHA_SPLIT:-200}
MAX_ROWS=${MAX_ROWS:-}
MAX_ROWS_MODE=${MAX_ROWS_MODE:-first}
RESUME_EVERY=${RESUME_EVERY:-32}
SMOKE_CRASH_AFTER=${SMOKE_CRASH_AFTER:-}
DATASETS=${DATASETS:-}
REPO_PREFIX=${REPO_PREFIX:-runs}
DOMAINS="A-OKVQA CUB-200 ScienceQA ImageNet iNaturalist"
STATE=$OUT_ROOT/.state   # stage markers and upload logs live outside the uploaded run folders
mkdir -p "$STATE"

NEED_8B=""; case " $RUNS " in *" 8b:"*) NEED_8B="--need_8b";; esac
# Cheap and idempotent (the 7 GB image download happens only once), so it runs every time.
$PY -m early_exit_probe.rerun_tools preflight --repo "$HF_REPO" $NEED_8B

stage() {  # stage RUN NAME CMD...: run CMD once; output appended to RUN's log for that stage
  local run=$1 name=$2; shift 2
  local mark=$STATE/$run/$name.done
  if [ -f "$mark" ]; then echo "[rerun] $run: $name already done"; return 0; fi
  echo "[rerun] $(date -u +%FT%TZ) $run: $name"
  local log=$OUT_ROOT/$run/logs/$name.log
  [ "$name" = upload ] && log=$STATE/$run/upload.log   # still being written while uploading
  mkdir -p "$(dirname "$log")" "$STATE/$run"
  local t0=$SECONDS
  "$@" 2>&1 | tee -a "$log"
  echo $((SECONDS - t0)) >> "$STATE/$run/$name.seconds"   # one line per attempt
  touch "$mark"
}

run_one() {  # run_one MODEL ABLATION SEED
  local model=$1 abl=$2 seed=$3
  local run=${model}_${abl}_s${seed}
  local dir=$OUT_ROOT/$run
  local extra=(--resume_every "$RESUME_EVERY")
  [ -n "$MAX_ROWS" ] && extra+=(--max_rows "$MAX_ROWS" --max_rows_mode "$MAX_ROWS_MODE")
  [ -n "$SMOKE_CRASH_AFTER" ] && extra+=(--crash_after_updates "$SMOKE_CRASH_AFTER")
  stage "$run" train $PY -m early_exit_probe.train_every_layer --domains $DOMAINS --seed "$seed" \
      --ablation "$abl" --model "$model" --output_dir "$dir" "${extra[@]}"
  local ck
  ck=$dir/$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['final_checkpoint'])" "$dir/train_done.json")
  local ds=(); [ -n "$DATASETS" ] && ds=(--datasets $DATASETS)
  stage "$run" diagnose $PY -m early_exit_probe.diagnose_routing --checkpoint "$ck" --limit "$LIMIT" "${ds[@]}"
  if [ "$abl" = no_agreement ]; then  # untrained agreement head: fixed-layer + margin exits only
    stage "$run" baselines $PY -m early_exit_probe.routing_baselines --rows "$ck/routing_diagnosis_rows.pt" \
        --sha_split "$SHA_SPLIT" --policies margin --out "$ck/baselines/sha$SHA_SPLIT"
  else
    stage "$run" baselines $PY -m early_exit_probe.routing_baselines --rows "$ck/routing_diagnosis_rows.pt" \
        --sha_split "$SHA_SPLIT" --write_thresholds "$ck/thresholds.json" --out "$ck/baselines/sha$SHA_SPLIT"
  fi
  stage "$run" run_info $PY -m early_exit_probe.rerun_tools run_info --run_dir "$dir" --settings \
      model="$model" ablation="$abl" seed="$seed" domains="$DOMAINS" limit="$LIMIT" sha_split="$SHA_SPLIT" \
      max_rows="${MAX_ROWS:-all}" datasets="${DATASETS:-all}"
  stage "$run" upload $PY -m early_exit_probe.rerun_tools upload --repo "$HF_REPO" --run_dir "$dir" \
      --path_in_repo "$REPO_PREFIX/$run"
}

failed=()
for spec in $RUNS; do
  IFS=: read -r model abl seed <<< "$spec"
  # Not `if ( run_one ... )`: bash ignores set -e inside an if condition, so a failed stage
  # would fall through to the next one (and could upload a broken run).
  set +e; ( set -e; run_one "$model" "$abl" "$seed" ); rc=$?; set -e
  if [ $rc -eq 0 ]; then
    echo "[rerun] $(date -u +%FT%TZ) ${model}_${abl}_s${seed}: complete and verified on the Hub"
  else
    echo "[rerun] $(date -u +%FT%TZ) ${model}_${abl}_s${seed}: FAILED (logs in $OUT_ROOT/${model}_${abl}_s${seed}/logs); continuing"
    failed+=("${model}_${abl}_s${seed}")
  fi
done
if [ ${#failed[@]} -gt 0 ]; then
  echo "[rerun] FAILED runs: ${failed[*]}. Fix the cause and rerun this script; finished stages are skipped."
  exit 1
fi
echo "[rerun] ALL DONE: every run uploaded and verified in $HF_REPO"
