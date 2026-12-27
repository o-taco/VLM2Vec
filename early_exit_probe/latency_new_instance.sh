#!/usr/bin/env bash
# Latency re-timing on a NEW GPU machine (the training host capped the GPU at 100 W).
# Needs HF_TOKEN and HF_REPO set. One command after cloning the repo:
#   bash early_exit_probe/latency_new_instance.sh 2>&1 | tee latency.log
# Steps (each safe to rerun):
#   1. refuse a power-capped or too-small GPU (MIN_POWER_W, default 300 W; MIN_GPU_GB, default 70)
#   2. pip install the pinned packages, then preflight (versions, HF login, private repo, eval images)
#   3. fetch the two latency run folders from the Hub and verify every file's hash
#   4. rerun_latency.sh: time with repeats, write run_info_latency.json, re-upload and verify
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$(dirname "$HERE")"
: "${HF_TOKEN:?set HF_TOKEN (not printed)}"
: "${HF_REPO:?set HF_REPO}"
PY=${PY:-python}
MIN_POWER_W=${MIN_POWER_W:-300}
MIN_GPU_GB=${MIN_GPU_GB:-70}
LATENCY_RUNS=${LATENCY_RUNS:-"2b_none_s26091615 8b_none_s26091615"}
OUT_ROOT=${OUT_ROOT:-early_exit_probe/outputs/reruns}
REPO_PREFIX=${REPO_PREFIX:-runs}
STATE=$OUT_ROOT/.state

echo "[setup] GPU:"
nvidia-smi --query-gpu=name,memory.total,power.limit,enforced.power.limit,power.max_limit --format=csv
read -r limit mem < <(nvidia-smi --query-gpu=enforced.power.limit,memory.total --format=csv,noheader,nounits \
  | head -1 | tr -d ' \r' | tr ',' ' ')
case "${limit%.*}${mem%.*}" in ''|*[!0-9]*)
  echo "[setup] STOP: could not read the power limit / memory (${limit} W, ${mem} MiB). Check nvidia-smi by hand."; exit 1;; esac
if [ "${limit%.*}" -lt "$MIN_POWER_W" ]; then
  echo "[setup] STOP: enforced power limit ${limit} W is under ${MIN_POWER_W} W; this GPU is capped. Pick another machine."
  exit 1
fi
if [ $(( ${mem%.*} / 1024 )) -lt "$MIN_GPU_GB" ]; then
  echo "[setup] STOP: ${mem} MiB of GPU memory; 8B at batch 32 needs about 46 GB plus headroom. Pick an 80 GB GPU."
  exit 1
fi
echo "[setup] power limit ${limit} W and ${mem} MiB: ok"

$PY -m pip install -q -r early_exit_probe/requirements_rerun.txt
$PY -m early_exit_probe.rerun_tools preflight --repo "$HF_REPO" --need_8b

for run in $LATENCY_RUNS; do
  if [ -f "$STATE/$run/fetch.done" ]; then echo "[setup] $run: already fetched"; continue; fi
  $PY -m early_exit_probe.rerun_tools fetch --repo "$HF_REPO" --run_dir "$OUT_ROOT/$run" \
      --path_in_repo "$REPO_PREFIX/$run"
  mkdir -p "$STATE/$run"
  touch "$STATE/$run/fetch.done" "$STATE/$run/upload.done"   # the folder is the verified Hub copy
done

bash early_exit_probe/rerun_latency.sh
