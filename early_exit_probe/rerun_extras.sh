#!/usr/bin/env bash
# Extra measurements for runs that rerun_all.sh has finished (run it after "ALL DONE"):
#   traincal  per-layer predictions on 2,000 held-out TRAINING-DOMAIN rows (every run), for
#             calibrating exits without any test-domain data   -> train_calibration_rows.pt
#   latency   measured GPU time per question at batch sizes 1, 8, 32 (one seed per model)
#                                                              -> latency_batched.json
#   then run_info_extras.json (git commit of this code) and a re-upload of the run folder,
#   verified file by file on the Hub like the main upload.
# Resumable like rerun_all.sh: finished stages are skipped, so after a crash rerun the same command.
# Same environment as rerun_all.sh: HF_TOKEN and HF_REPO (never printed), optional ENV_FILE, PY,
# OUT_ROOT, REPO_PREFIX. RUNS defaults to all five; LATENCY_RUNS to the main seed of each model.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(dirname "$HERE")
cd "$REPO"
if [ -n "${ENV_FILE:-}" ]; then
  [ -f "$ENV_FILE" ] || { echo "[extras] ENV_FILE $ENV_FILE not found"; exit 1; }
  set -a; . "$ENV_FILE"; set +a
fi
: "${HF_TOKEN:?set HF_TOKEN (not printed)}"
: "${HF_REPO:?set HF_REPO}"
export EARLY_EXIT_IMAGE_SIZE=336
export PYTHONUNBUFFERED=1
PY=${PY:-python}
RUNS=${RUNS:-"2b:none:26091615 2b:none:26091616 2b:none:26091617 2b:no_agreement:26091615 8b:none:26091615"}
LATENCY_RUNS=${LATENCY_RUNS:-"2b_none_s26091615 8b_none_s26091615"}
OUT_ROOT=${OUT_ROOT:-early_exit_probe/outputs/reruns}
REPO_PREFIX=${REPO_PREFIX:-runs}
STATE=$OUT_ROOT/.state

stage() {  # same contract as rerun_all.sh
  local run=$1 name=$2; shift 2
  local mark=$STATE/$run/$name.done
  if [ -f "$mark" ]; then echo "[extras] $run: $name already done"; return 0; fi
  echo "[extras] $(date -u +%FT%TZ) $run: $name"
  local log=$OUT_ROOT/$run/logs/$name.log
  [ "$name" = upload_extras ] && log=$STATE/$run/upload_extras.log
  mkdir -p "$(dirname "$log")" "$STATE/$run"
  local t0=$SECONDS
  "$@" 2>&1 | tee -a "$log"
  echo $((SECONDS - t0)) >> "$STATE/$run/$name.seconds"
  touch "$mark"
}

extras_one() {  # extras_one MODEL ABLATION SEED
  local model=$1 abl=$2 seed=$3
  local run=${model}_${abl}_s${seed}
  local dir=$OUT_ROOT/$run
  [ -f "$STATE/$run/upload.done" ] || { echo "[extras] $run: main queue not finished (no upload.done); run rerun_all.sh first"; return 1; }
  local ck
  ck=$dir/$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['final_checkpoint'])" "$dir/train_done.json")
  stage "$run" traincal $PY -m early_exit_probe.dump_train_calibration --checkpoint "$ck"
  case " $LATENCY_RUNS " in
    *" $run "*)
      local pol=(margin agreement); [ "$abl" = no_agreement ] && pol=(margin)
      stage "$run" latency $PY -m early_exit_probe.latency_batched --checkpoint "$ck" --policies "${pol[@]}";;
  esac
  stage "$run" run_info_extras $PY -m early_exit_probe.rerun_tools run_info --run_dir "$dir" \
      --out run_info_extras.json --settings stage=extras model="$model" ablation="$abl" seed="$seed"
  stage "$run" upload_extras $PY -m early_exit_probe.rerun_tools upload --repo "$HF_REPO" --run_dir "$dir" \
      --path_in_repo "$REPO_PREFIX/$run"
}

failed=()
for spec in $RUNS; do
  IFS=: read -r model abl seed <<< "$spec"
  set +e; ( set -e; extras_one "$model" "$abl" "$seed" ); rc=$?; set -e
  if [ $rc -eq 0 ]; then
    echo "[extras] $(date -u +%FT%TZ) ${model}_${abl}_s${seed}: extras complete and verified on the Hub"
  else
    echo "[extras] ${model}_${abl}_s${seed}: FAILED (logs in $OUT_ROOT/${model}_${abl}_s${seed}/logs); continuing"
    failed+=("${model}_${abl}_s${seed}")
  fi
done
if [ ${#failed[@]} -gt 0 ]; then
  echo "[extras] FAILED runs: ${failed[*]}. Fix the cause and rerun; finished stages are skipped."
  exit 1
fi
echo "[extras] ALL EXTRAS DONE: every run re-uploaded and verified in $HF_REPO"
