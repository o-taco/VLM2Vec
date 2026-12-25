"""Checks a smoke_test.sh run end to end and estimates the full queue's runtime.

For every smoke run it checks: training resumed after the injected crash and finished with the
expected number of updates; the pool has every domain (and, for no_agreement, no agreement
rows); losses are finite; the checkpoint records its model; the per-question predictions cover
every eval set, every layer and the requested number of rows; routing results have the right
policies; run_info.json exists; the Hub repo is private, every file's hash matches the Hub,
and the predictions file downloaded back from the Hub equals the local one.

Then it extrapolates measured seconds per row (training loop, and each eval set's dump, both
timed without model loading) to the full runs. A 24-row training sample is noisy; treat the
estimate as +-30%.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from early_exit_probe import rerun_tools as R

DOMAINS = ("A-OKVQA", "CUB-200", "ScienceQA", "ImageNet", "iNaturalist")
EVAL_SETS = ("N24News", "HatefulMemes", "VOC2007", "ImageNet-A", "ImageNet-R", "ObjectNet", "Country211",
             "Visual7W", "ScienceQA", "A-OKVQA")
FULL_TRAIN_ROWS = {"none": 8192, "no_agreement": 6400}
FULL_EVAL_ROWS_PER_SET = 1000  # --limit 1000; an upper bound if a set is smaller
FULL_QUEUE = [("2b", "none")] * 3 + [("2b", "no_agreement"), ("8b", "none")]

failures = []


def check(ok, msg):
    print(("  ok    " if ok else "  FAIL  ") + msg)
    if not ok:
        failures.append(msg)


def seconds(state, run, stage):
    f = state / run / f"{stage}.seconds"
    return sum(int(x) for x in f.read_text().split()) if f.exists() else None


def check_run(run_dir, state, args):
    run = run_dir.name
    model, rest = run.split("_", 1)
    abl = rest.rsplit("_s", 1)[0]
    print(f"\n[{run}]")
    done = json.load(open(run_dir / "train_done.json"))
    man = json.load(open(run_dir / "pool_manifest.json"))
    n_rows = len(man["rows"])
    check(n_rows == args.max_rows, f"trained on {n_rows} rows (asked for {args.max_rows})")
    check(done["n_updates"] == math.ceil(n_rows / 8), f"{done['n_updates']} updates = ceil({n_rows}/8)")
    check(done["resumed_after_updates"] == [args.crash_after],
          f"resumed after the injected crash at update {args.crash_after} (got {done['resumed_after_updates']})")
    check(not (run_dir / "resume_state.pt").exists(), "resume state removed after training finished")
    doms = {r[0] for r in man["rows"]}
    roles = {r[1] for r in man["rows"]}
    check(doms == set(DOMAINS), f"all 5 training domains in the pool ({sorted(doms)})")
    if abl == "no_agreement":
        check(roles == {"answer"}, "no_agreement pool has answer-fit rows only")
    else:
        check(roles == {"answer", "agreement"}, "pool has both answer-fit and agreement-fit rows")
    log = [json.loads(l) for l in open(run_dir / "train_log.jsonl")]
    losses = [v for rec in log for k, v in rec.items() if k.endswith("_loss")]
    check(bool(losses) and all(math.isfinite(v) for v in losses), f"{len(losses)} logged losses, all finite")

    ck = run_dir / done["final_checkpoint"]
    cfg = json.load(open(ck / "probe_config.json"))
    check(cfg.get("model_id") == R_MODELS[model], f"checkpoint records model {cfg.get('model_id')}")
    depth = cfg["max_depth"]
    rows = torch.load(ck / "routing_diagnosis_rows.pt", weights_only=True)
    check(set(rows) == set(EVAL_SETS), f"predictions for all {len(EVAL_SETS)} eval sets")
    for name, per in rows.items():
        n = {len(per[d]["pred"]) for d in per}
        ok = sorted(per) == list(range(1, depth + 1)) and n == {args.limit}
        ok &= all(set(per[d]) >= {"pred", "correct", "agreement_prob", "answer_margin"} for d in per)
        check(ok, f"{name}: layers 1..{depth}, {n} rows, all fields")
    base = json.load(open(ck / f"baselines/sha{args.sha_split}.json"))
    check(len(base["static"]["all"]) == depth, f"fixed-layer curve has {depth} points")
    if abl == "no_agreement":
        check(base["policies"] == ["margin"] and "main" not in base, "routing: margin only, no agreement policy")
        check(not (ck / "thresholds.json").exists(), "no agreement thresholds written")
    else:
        check({"main", "main_maxprob", "main_margin"} <= set(base), "routing: agreement, maxprob and margin")
        check((ck / "thresholds.json").exists(), "agreement thresholds written")
    info = json.load(open(run_dir / "run_info.json"))
    check(bool(info.get("git_commit")) and bool(info.get("pip_freeze")), "run_info has git commit and pip freeze")

    # Hub: private, every file matches (independent of the upload's own check), predictions round-trip.
    path_in_repo = f"{args.repo_prefix}/{run}"
    try:
        R.verify(argparse.Namespace(repo=args.repo, run_dir=str(run_dir), path_in_repo=path_in_repo))
        check(True, "Hub copy verified file by file, repo private")
    except SystemExit as e:
        check(False, f"Hub verification: {e}")
    from huggingface_hub import hf_hub_download
    rel = (ck / "routing_diagnosis_rows.pt").relative_to(run_dir).as_posix()
    with tempfile.TemporaryDirectory() as tmp:
        got = torch.load(hf_hub_download(args.repo, f"{path_in_repo}/{rel}", local_dir=tmp, token=R.token()),
                         weights_only=True)
    same = all(torch.equal(got[n][d][f], rows[n][d][f]) for n in rows for d in rows[n] for f in rows[n][d])
    check(same, "predictions downloaded from the Hub equal the local file")

    timing = json.load(open(ck / "routing_diagnosis_rows.timing.json"))
    check(set(timing) == set(EVAL_SETS), "eval timing recorded for every set")
    return {"run": run, "model": model, "ablation": abl, "train_s_per_row": done["seconds_per_row"],
            "eval_s_per_row": {n: t["seconds"] / t["rows"] for n, t in timing.items()},
            "diagnose_stage_s": seconds(state, run, "diagnose"),
            "peak_mem_gb": done["peak_mem_gb"], "gpu_total_gb": done["gpu_total_gb"], "gpu": info.get("gpu")}


R_MODELS = {"2b": "Qwen/Qwen3-VL-2B-Instruct", "8b": "Qwen/Qwen3-VL-8B-Instruct"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--repo_prefix", required=True)
    ap.add_argument("--max_rows", type=int, required=True)
    ap.add_argument("--limit", type=int, required=True)
    ap.add_argument("--sha_split", type=int, required=True)
    ap.add_argument("--crash_after", type=int, required=True)
    args = ap.parse_args()
    out_root = Path(args.out_root)
    stats = [check_run(d, out_root / ".state", args) for d in sorted(out_root.iterdir())
             if d.is_dir() and not d.name.startswith(".")]

    print("\nSpeed and memory:")
    for s in stats:
        frac = s["peak_mem_gb"] / s["gpu_total_gb"]
        ev = s["eval_s_per_row"]
        print(f"  {s['run']}: train {s['train_s_per_row']:.2f} s/row, eval {sum(ev.values()) / len(ev):.2f} s/row "
              f"(slowest {max(ev, key=ev.get)} {max(ev.values()):.2f}), peak training memory "
              f"{s['peak_mem_gb']:.1f} of {s['gpu_total_gb']:.0f} GB ({100 * frac:.0f}%) on {s['gpu']}")
        if frac > 0.9:
            print("    WARNING: over 90% of GPU memory on a 24-row sample; full runs may hit longer prompts")
    by_run = {(s["model"], s["ablation"]): s for s in stats}
    by_model = {}
    for s in stats:
        by_model.setdefault(s["model"], s)
    total, missing = 0.0, set()
    print("\nEstimated full runtime (training + per-question dump, excluding model loading and downloads):")
    for model, abl in FULL_QUEUE:
        s = by_run.get((model, abl), by_model.get(model))  # same model's other run if this one wasn't smoked
        if s is None:
            missing.add(model)
            continue
        h = (s["train_s_per_row"] * FULL_TRAIN_ROWS[abl] + sum(v * FULL_EVAL_ROWS_PER_SET for v in s["eval_s_per_row"].values())) / 3600
        total += h
        print(f"  {model} {abl}: ~{h:.1f} h")
    print(f"  total measured: ~{total:.1f} h" + (f" (no smoke data for {sorted(missing)}; run SMOKE_MODELS=\"{' '.join(sorted(missing))}\" on that GPU)" if missing else ""))
    json.dump({"stats": stats, "estimated_hours": total, "failures": failures},
              open(out_root / "smoke_report.json", "w"), indent=2)
    if failures:
        raise SystemExit(f"\nSMOKE TEST FAILED: {len(failures)} check(s) failed")
    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
