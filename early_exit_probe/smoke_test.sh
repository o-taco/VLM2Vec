#!/usr/bin/env bash
# End-to-end smoke test of rerun_all.sh on the GPU you are about to use: tiny training pool
# (24 rows spread over all 5 domains and both roles), 40 eval rows per set, real upload to the
# PRIVATE repo under smoke/<timestamp>/, and a full check of everything it wrote.
#   pass 1: training is killed on purpose after update 2 (must fail, nothing uploaded)
#   pass 2: the same command must resume training and finish every stage
#   then:   smoke_check.py checks outputs, the Hub copy and a download round trip, and prints
#           speed, peak memory and a runtime estimate for the full queue.
# Usage (same environment as rerun_all.sh):
#   ENV_FILE=/workspace/.env bash early_exit_probe/smoke_test.sh                      # 2B
#   ENV_FILE=/workspace/.env SMOKE_MODELS=8b bash early_exit_probe/smoke_test.sh      # on the 8B GPU
# Takes about 15-30 minutes on first use (model, data and 7 GB eval-image downloads), less after.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(dirname "$HERE")
cd "$REPO"
if [ -n "${ENV_FILE:-}" ]; then
  [ -f "$ENV_FILE" ] || { echo "[smoke] ENV_FILE $ENV_FILE not found"; exit 1; }
  set -a; . "$ENV_FILE"; set +a
fi
: "${HF_TOKEN:?set HF_TOKEN (not printed)}"
: "${HF_REPO:?set HF_REPO}"
PY=${PY:-python}
SMOKE_MODELS=${SMOKE_MODELS:-2b}
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
export OUT_ROOT=early_exit_probe/outputs/smoke/$STAMP REPO_PREFIX=smoke/$STAMP
export MAX_ROWS=24 MAX_ROWS_MODE=spread RESUME_EVERY=1 LIMIT=40 SHA_SPLIT=10
CRASH_AFTER=2
RUNS=""
for m in $SMOKE_MODELS; do RUNS+="$m:none:1 "; done
case " $SMOKE_MODELS " in *" 2b "*) RUNS+="2b:no_agreement:1";; esac
export RUNS

echo "[smoke] pass 1 of 2: runs '$RUNS', training crashes on purpose after update $CRASH_AFTER"
set +e; SMOKE_CRASH_AFTER=$CRASH_AFTER bash "$HERE/rerun_all.sh"; rc=$?; set -e
[ $rc -ne 0 ] || { echo "[smoke] FAIL: pass 1 should have failed at the injected crash"; exit 1; }
for spec in $RUNS; do
  IFS=: read -r model abl seed <<< "$spec"; run=${model}_${abl}_s${seed}
  [ -f "$OUT_ROOT/$run/resume_state.pt" ] || { echo "[smoke] FAIL: $run left no resume state"; exit 1; }
  [ ! -f "$OUT_ROOT/.state/$run/upload.done" ] || { echo "[smoke] FAIL: $run uploaded after a crash"; exit 1; }
done
echo "[smoke] pass 1 failed as intended: resume states saved, nothing uploaded"

echo "[smoke] pass 2 of 2: same command, must resume and finish"
bash "$HERE/rerun_all.sh"

$PY -m early_exit_probe.smoke_check --out_root "$OUT_ROOT" --repo "$HF_REPO" --repo_prefix "$REPO_PREFIX" \
    --max_rows "$MAX_ROWS" --limit "$LIMIT" --sha_split "$SHA_SPLIT" --crash_after "$CRASH_AFTER"
echo "[smoke] report: $OUT_ROOT/smoke_report.json; Hub copy: $HF_REPO/$REPO_PREFIX (safe to delete)"
