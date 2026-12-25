"""Goldilocks analysis: every table is generated from the saved per-question predictions
(routing_diagnosis_rows.pt of each run). No number is typed in by hand.

PROTOCOL (fixed before seeing the rerun results; change it only with a stated reason)
  Split       Per eval set, the paper's SHA-256 split: 200 dev rows, the rest are test rows
              (same rows as the saved summaries, so they stay comparable).
  Metric      Macro accuracy over the 10 eval sets; seeds are averaged.
  Fixed layer Chosen on DEV rows only: the smallest layer whose dev accuracy (mean over the
              config's seeds) is within --tolerance points of dev full-depth accuracy.
  Exit rules  Sequential per-layer cutoffs (paper Sec. 3.4) for the top-two margin, the
              agreement head and max-prob. For each depth budget (a fraction of the layers) the
              calibration target is chosen so the DEV mean exit depth is closest to the budget;
              cutoffs are fitted on dev rows and applied unchanged to test rows.
  Matching    Each rule is compared to a fixed exit at the rule's own test mean depth: the
              fixed-layer accuracy curve interpolated between the two nearest layers (what
              sending that fraction of inputs to each layer would score). This uses test
              predictions' exit depths, never labels, and no choice is made on test rows.
  Intervals   Paired bootstrap over test questions, stratified by eval set, the same
              resampled questions for every method, seed and model (so differences are paired).
              It covers question sampling only; dev-fitted choices are held fixed, and seed
              variation is shown separately as the per-seed range.
  Verdicts    "Matches full depth": the 95% CI of (fixed - full) lies above -tolerance.
              "Margin beats fixed": the CI of (margin - depth-matched fixed) lies above 0.
              "No exit head needed": the CI of (agreement gain - margin gain) is not above 0.

Usage:
  python -m early_exit_probe.analyze_goldilocks --download --repo USER/NAME --runs_dir DIR
  python -m early_exit_probe.analyze_goldilocks --runs_dir DIR [--out early_exit_probe/results/goldilocks]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from early_exit_probe.routing_baselines import (CLASSIFICATION, VQA, concat, fit_sequential, route, run_policy,
                                                sha_split, static_curve, subset, summarize, to_numpy)

EVAL_SETS = (*CLASSIFICATION, *VQA)
SCORE = {"margin": "answer_margin", "agreement": "agreement_prob", "maxprob": "answer_maxprob"}
FRACTIONS = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65)
TABLE_FRACTIONS = (0.30, 0.40, 0.50, 0.60)
TAU_GRID = np.round(np.arange(0.20, 0.9995, 0.002), 4)
N_DEV = 200
RESULTS = Path(__file__).resolve().parent / "results"
OLD_FIGURE_DATA = RESULTS / "figure_data_5d.json"
OLD_SUMMARY = RESULTS / "repro2b_5d_summary.json"
OLD_SEEDS = (26091615, 26091616, 26091617)  # "Main (seed 1..3)" in figure_data_5d.json


# ---------------------------------------------------------------- loading

def download(repo, runs_dir):
    import os
    from huggingface_hub import snapshot_download
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set")
    snapshot_download(repo, repo_type="model", local_dir=runs_dir, token=token,
                      allow_patterns=["runs/*/train_done.json", "runs/*/run_info.json", "runs/*/pool_manifest.json",
                                      "runs/*/checkpoint-*/probe_config.json",
                                      "runs/*/checkpoint-*/routing_diagnosis_rows.pt"])


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def load_runs(runs_dir):
    runs = []
    for done in sorted(Path(runs_dir).glob("**/train_done.json")):
        d = done.parent
        model, rest = d.name.split("_", 1)
        abl, seed = rest.rsplit("_s", 1)
        rows_path = d / json.load(open(done))["final_checkpoint"] / "routing_diagnosis_rows.pt"
        if not rows_path.exists():
            print(f"[analyze] skipping {d.name}: no predictions file")
            continue
        rows = to_numpy(torch.load(rows_path, weights_only=True))
        names = [n for n in EVAL_SETS if n in rows]
        missing = [n for n in EVAL_SETS if n not in rows]
        if missing:
            raise SystemExit(f"{d.name} is missing eval sets {missing}")
        L = max(rows[names[0]])
        dev, test = {}, {}
        for n in names:
            m = sha_split(n, len(rows[n][L]["pred"]), N_DEV)
            dev[n], test[n] = subset(rows[n], m), subset(rows[n], ~m)
        runs.append({"name": d.name, "model": model, "ablation": abl, "seed": int(seed), "L": L, "rows": rows,
                     "dev": dev, "test": test, "names": names, "rows_file": str(rows_path),
                     "rows_sha256": sha256(rows_path)})
    if not runs:
        raise SystemExit(f"no runs with predictions under {runs_dir}")
    sizes = {tuple(len(r["test"][n][r["L"]]["pred"]) for n in EVAL_SETS) for r in runs}
    if len(sizes) != 1:
        raise SystemExit(f"runs have different test-row counts per set {sizes}; pairing needs the same rows")
    return runs


# ---------------------------------------------------------------- per-run computations (no bootstrap yet)

def macro_static(per_set, L):
    return np.array([np.mean([100 * per_set[n][d]["correct"].mean() for n in EVAL_SETS]) for d in range(1, L + 1)])


def fit_budgets(run, policy):
    """For each budget fraction: the dev-fitted cutoffs whose dev mean depth is closest to it."""
    score = SCORE[policy]
    if policy == "agreement" and run["ablation"] == "no_agreement":
        return None  # its agreement head is untrained: the column exists but means nothing
    if score not in run["dev"][EVAL_SETS[0]][1]:
        return None
    pool = concat([run["dev"][n] for n in EVAL_SETS])
    sweep = []
    for tau in TAU_GRID:
        cut = fit_sequential(pool, score, tau)
        depth = np.mean([route(run["dev"][n], score, cut)[0].mean() for n in EVAL_SETS])
        sweep.append((float(tau), float(depth), cut))
    out = {}
    for f in FRACTIONS:
        target = f * run["L"]
        tau, dev_depth, cut = min(sweep, key=lambda s: (abs(s[1] - target), -s[0]))
        exits = {n: route(run["test"][n], score, cut) for n in EVAL_SETS}
        out[f] = {"tau": tau, "dev_depth": dev_depth, "target_depth": target,
                  "reachable": abs(dev_depth - target) <= 0.5,
                  "exit_depth": {n: e for n, (e, _) in exits.items()},
                  "correct": {n: c for n, (_, c) in exits.items()},
                  "cutoffs": {int(k): v for k, v in cut.items()}}
    return out


# ---------------------------------------------------------------- bootstrap

class Boot:
    """Index 0 is the observed sample; 1..R are paired, set-stratified resamples."""

    def __init__(self, n_per_set, R, seed):
        rng = np.random.default_rng(seed)
        self.W = {n: np.vstack([np.ones((1, k), np.float32),
                                rng.multinomial(k, np.full(k, 1 / k), size=R).astype(np.float32)])
                  for n, k in n_per_set.items()}
        self.n = n_per_set

    def macro(self, per_set):  # per_set[n]: (n_rows,) or (L, n_rows) -> (R+1,) or (L, R+1)
        return np.mean([np.asarray(per_set[n], np.float32) @ self.W[n].T / self.n[n] for n in EVAL_SETS], axis=0)


def interp_rows(static, depth):
    """static (L, R+1) accuracy at layers 1..L; depth (R+1,) -> accuracy at that depth per replicate."""
    L = static.shape[0]
    lo = np.clip(np.floor(depth).astype(int), 1, L - 1)
    frac = depth - lo
    cols = np.arange(static.shape[1])
    return static[lo - 1, cols] * (1 - frac) + static[lo, cols] * frac


def run_stats(run, boot, fits):
    L = run["L"]
    static = 100 * boot.macro({n: np.stack([run["test"][n][d]["correct"] for d in range(1, L + 1)])
                               for n in EVAL_SETS})
    pol = {}
    for p, f_out in fits.items():
        if f_out is None:
            continue
        pol[p] = {}
        for f, fit in f_out.items():
            acc = 100 * boot.macro(fit["correct"])
            depth = boot.macro(fit["exit_depth"])
            fixed = interp_rows(static, depth)
            pol[p][f] = {"acc": acc, "depth": depth, "fixed": fixed, "gain": acc - fixed}
    return {"static": static, "pol": pol}


def ci(x):
    return {"est": float(x[0]), "lo": float(np.percentile(x[1:], 2.5)), "hi": float(np.percentile(x[1:], 97.5))}


def fmt(c, signed=True, nd=1):
    s = "+" if signed else ""
    return f"{c['est']:{s}.{nd}f} [{c['lo']:{s}.{nd}f}, {c['hi']:{s}.{nd}f}]"


# ---------------------------------------------------------------- config-level analysis

def analyze_config(runs, boot, tol, label):
    L = runs[0]["L"]
    dev_static = np.mean([macro_static(r["dev"], L) for r in runs], axis=0)
    L_star = int(next(d for d in range(1, L + 1) if dev_static[d - 1] >= dev_static[L - 1] - tol))
    per_seed_L = [int(next(d for d in range(1, L + 1) if macro_static(r["dev"], L)[d - 1]
                           >= macro_static(r["dev"], L)[L - 1] - tol)) for r in runs]
    fits = {r["name"]: {p: fit_budgets(r, p) for p in SCORE} for r in runs}
    stats = [run_stats(r, boot, fits[r["name"]]) for r in runs]
    static = np.mean([s["static"] for s in stats], axis=0)           # (L, R+1)
    full = static[L - 1]
    posthoc_layer = round(16 * L / 28)                               # "layer 16 of 28", scaled
    out = {"label": label, "runs": [r["name"] for r in runs], "seeds": [r["seed"] for r in runs], "L": L,
           "full": ci(full), "full_per_seed": [float(s["static"][L - 1][0]) for s in stats],
           "dev_curve": dev_static.tolist(), "test_curve": static[:, 0].tolist(),
           "L_star": L_star, "L_star_per_seed": per_seed_L,
           "fixed_L_star": ci(static[L_star - 1]), "fixed_minus_full": ci(static[L_star - 1] - full),
           "posthoc_layer": posthoc_layer, "posthoc_minus_full": ci(static[posthoc_layer - 1] - full),
           "per_set": {n: {"full": float(np.mean([100 * r["test"][n][L]["correct"].mean() for r in runs])),
                           "fixed_L_star": float(np.mean([100 * r["test"][n][L_star]["correct"].mean() for r in runs]))}
                       for n in EVAL_SETS},
           "budgets": {}}
    policies = [p for p in SCORE if all(p in s["pol"] for s in stats)]
    for f in FRACTIONS:
        b = {"fraction": f, "target_depth": f * L}
        mean = {p: {k: np.mean([s["pol"][p][f][k] for s in stats], axis=0) for k in ("acc", "depth", "fixed", "gain")}
                for p in policies}
        for p in policies:
            b[p] = {k: ci(v) for k, v in mean[p].items()}
            b[p]["tau_per_seed"] = [fits[r["name"]][p][f]["tau"] for r in runs]
            b[p]["dev_depth_per_seed"] = [fits[r["name"]][p][f]["dev_depth"] for r in runs]
            b[p]["reachable"] = all(fits[r["name"]][p][f]["reachable"] for r in runs)
            b[p]["acc_per_seed"] = [float(s["pol"][p][f]["acc"][0]) for s in stats]
        if "margin" in policies and "agreement" in policies:
            b["agreement_minus_margin_gain"] = ci(mean["agreement"]["gain"] - mean["margin"]["gain"])
        out["budgets"][f] = b
    out["_arrays"] = {"static": static, "pol": {p: {f: np.mean([s["pol"][p][f]["gain"] for s in stats], axis=0)
                                                    for f in FRACTIONS} for p in policies},
                      "per_seed_stats": stats}
    out["policies"] = policies
    return out


def verdicts(res, tol):
    v = []
    for key, r in res.items():
        L = r["L"]
        c = r["fixed_minus_full"]
        ok = c["lo"] > -tol
        v.append(f"[{r['label']}] Fixed exit at layer {r['L_star']} of {L} (chosen on dev rows; per-seed choices "
                 f"{r['L_star_per_seed']}) vs full depth: {fmt(c)} points. "
                 + ("Within the -%.1f-point tolerance: SUPPORTS 'a fixed cut matches the full model'." % tol if ok else
                    "Not shown to be within %.1f points: DOES NOT SUPPORT 'a fixed cut matches the full model'." % tol))
        if r["label"].startswith("2B") and abs(r["L_star"] - 16) > 2:
            v.append(f"[{r['label']}] The dev-chosen layer ({r['L_star']}) is not 'around 16' (more than 2 layers away).")
        if "margin" in r["policies"]:
            ok_b = [f for f, b in r["budgets"].items() if b["margin"]["reachable"]]
            skipped = [f for f in r["budgets"] if f not in ok_b]
            if skipped:
                v.append(f"[{r['label']}] Margin budgets {skipped} (fractions of depth) could not be matched on dev "
                         f"rows within 0.5 layers and are left out of the verdicts below.")
            wins = [f for f in ok_b if r["budgets"][f]["margin"]["gain"]["lo"] > 0]
            losses = [f for f in ok_b if r["budgets"][f]["margin"]["gain"]["hi"] < 0]
            unclear = [f for f in ok_b if f not in wins and f not in losses]
            d = lambda fs: ", ".join(f"{r['budgets'][f]['margin']['depth']['est']:.1f}" for f in fs) or "none"
            v.append(f"[{r['label']}] Margin minus depth-matched fixed exit is significantly POSITIVE at mean depths "
                     f"{d(wins)}; significantly NEGATIVE at {d(losses)}; unclear at {d(unclear)}.")
            early = [f for f in ok_b if r["budgets"][f]["margin"]["depth"]["est"] < 15 * L / 28]
            not_shown = [f for f in early if f not in wins]
            if not_shown:
                v.append(f"[{r['label']}] AGAINST the hypothesis: below depth {15 * L / 28:.1f}, margin is not shown "
                         f"better than fixed at depth(s) {d(not_shown)}.")
        if "agreement" in r["policies"]:
            both = [f for f, b in r["budgets"].items() if b["margin"]["reachable"] and b["agreement"]["reachable"]]
            better = [f for f in both if r["budgets"][f]["agreement_minus_margin_gain"]["lo"] > 0]
            worse = [f for f in both if r["budgets"][f]["agreement_minus_margin_gain"]["hi"] < 0]
            if worse:
                v.append(f"[{r['label']}] Margin beats the agreement head (depth-adjusted) at fraction(s) {worse}.")
            if better:
                v.append(f"[{r['label']}] AGAINST 'no learned exit head needed': the agreement head beats margin "
                         f"(depth-adjusted) at fraction(s) {better}.")
            else:
                v.append(f"[{r['label']}] The agreement head is not significantly better than margin at any budget.")
    return v


# ---------------------------------------------------------------- ablation and cross-model comparisons

def paired_diff(a, b, boot):
    """Same-question comparison between two configs (a minus b) at full depth, at each one's own
    dev-chosen fixed layer, and margin accuracy at each budget."""
    A, B = a["_arrays"], b["_arrays"]
    out = {"full": ci(A["static"][a["L"] - 1] - B["static"][b["L"] - 1]),
           "fixed_L_star": ci(A["static"][a["L_star"] - 1] - B["static"][b["L_star"] - 1]), "margin_acc": {}}
    for f in FRACTIONS:
        if "margin" in a["policies"] and "margin" in b["policies"]:
            ma = np.mean([s["pol"]["margin"][f]["acc"] for s in A["per_seed_stats"]], axis=0)
            mb = np.mean([s["pol"]["margin"][f]["acc"] for s in B["per_seed_stats"]], axis=0)
            out["margin_acc"][f] = ci(ma - mb)
    return out


# ---------------------------------------------------------------- comparison with saved summaries

def old_protocol(run):
    """The saved summaries' own procedure (routing_baselines.py at target 0.9 and its sweep)."""
    names = list(EVAL_SETS)
    evals = {n: run["test"][n] for n in names}
    cal_pool = concat([run["dev"][n] for n in names])
    out = {"static": {p["depth"]: p["acc"] for p in static_curve(evals, names)["all"]}}
    for policy in ("agreement", "margin", "maxprob"):
        if SCORE[policy] not in cal_pool[1]:
            continue
        _, per, _ = run_policy(evals, cal_pool, SCORE[policy], 0.90)
        out[policy] = summarize(per, names)["all"]
        sweep = []
        for t in np.round(np.arange(0.70, 0.995 + 1e-9, 0.005), 4):
            _, per_t, _ = run_policy(evals, cal_pool, SCORE[policy], t)
            s = summarize(per_t, names)["all"]
            sweep.append((s["mean_depth"], s["routed_acc"]))
        x, y = np.array(sorted(sweep)).T
        out[f"{policy}@12"] = float(np.interp(12, x, y, left=np.nan, right=np.nan))
    return out


def compare_saved(runs, tol_acc=0.5, tol_depth=0.5):
    fig = json.load(open(OLD_FIGURE_DATA))["runs"]
    summ = json.load(open(OLD_SUMMARY))["methods"]
    rows = []
    for r in runs:
        if r["model"] != "2b" or r["ablation"] != "none" or r["seed"] not in OLD_SEEDS:
            continue
        k = OLD_SEEDS.index(r["seed"])
        old_run = fig[f"Main (seed {k + 1})"]
        new = old_protocol(r)
        def add(metric, old, new_v, tol):
            rows.append({"run": r["name"], "metric": metric, "old": old, "new": new_v, "diff": new_v - old,
                         "flag": abs(new_v - old) > tol})
        add("full-depth accuracy", old_run["main"]["final_acc"], new["static"][r["L"]], tol_acc)
        for d in (8, 12, 14, 15, 16, 18, 20, 24):
            add(f"fixed layer {d}", old_run["static"][str(d)], new["static"][d], tol_acc)
        add("agreement@0.9 accuracy", old_run["main"]["routed_acc"], new["agreement"]["routed_acc"], tol_acc)
        add("agreement@0.9 mean depth", old_run["main"]["mean_depth"], new["agreement"]["mean_depth"], tol_depth)
        for p, key in (("margin", "main_margin"), ("maxprob", "main_maxprob")):
            add(f"{p}@0.9 accuracy", summ[key]["all"]["routed_acc"]["per_seed"][k], new[p]["routed_acc"], tol_acc)
            add(f"{p}@0.9 mean depth", summ[key]["all"]["mean_depth"]["per_seed"][k], new[p]["mean_depth"], tol_depth)
        for p in ("agreement", "margin", "maxprob"):
            x, y = np.array(sorted((s["mean_depth"], s["routed_acc"]) for s in old_run["sweeps"][p])).T
            add(f"{p} at depth 12 (interpolated)", float(np.interp(12, x, y)), new[f"{p}@12"], tol_acc)
    return rows


# ---------------------------------------------------------------- tables

def md_table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]) + "\n"


def tex_table(header, rows):
    esc = lambda s: str(s).replace("%", r"\%").replace("_", r"\_").replace("±", r"$\pm$")
    return ("\\begin{tabular}{" + "l" * len(header) + "}\n\\toprule\n" + " & ".join(map(esc, header)) + " \\\\\n\\midrule\n"
            + "".join(" & ".join(map(esc, r)) + " \\\\\n" for r in rows) + "\\bottomrule\n\\end{tabular}\n")


def write(out, name, header, rows, note=""):
    (out / f"{name}.md").write_text(md_table(header, rows) + (f"\n{note}\n" if note else ""))
    (out / f"{name}.tex").write_text(tex_table(header, rows))


def make_tables(res, ablation, cross, comparison, out, tol, n_boot):
    note = (f"Test rows only; 95% paired bootstrap CIs over test questions ({n_boot} resamples, stratified by "
            f"eval set). Layer and thresholds chosen on the 200 dev rows per set. Tolerance {tol} points.")
    rows = []
    for r in res.values():
        rows.append([r["label"], f"{r['full']['est']:.1f}", f"{r['L_star']} / {r['L']}", f"{r['fixed_L_star']['est']:.1f}",
                     fmt(r["fixed_minus_full"]), ", ".join(map(str, r["L_star_per_seed"])),
                     f"{r['posthoc_layer']}: {fmt(r['posthoc_minus_full'])}"])
    write(out, "table_fixed_layer", ["Model", "Full depth", "Fixed layer (dev)", "Fixed acc.", "Fixed - full [95% CI]",
                                     "Per-seed dev layer", "Layer 16-of-28 (post hoc) - full"], rows, note)
    for key, r in res.items():
        rows = []
        for f in TABLE_FRACTIONS:
            b = r["budgets"][f]
            m = b.get("margin")
            a = b.get("agreement")
            row = [f"{f:.2f} ({b['target_depth']:.1f})", f"{m['depth']['est']:.1f}" if m else "-",
                   f"{m['fixed']['est']:.1f}" if m else "-", f"{m['acc']['est']:.1f}" + ("" if m["reachable"] else "*") if m else "-",
                   fmt(m["gain"]) if m else "-"]
            if "agreement" in r["policies"]:
                row += [f"{a['acc']['est']:.1f} (d={a['depth']['est']:.1f})" + ("" if a["reachable"] else "*"),
                        fmt(a["gain"]), fmt(b["agreement_minus_margin_gain"])]
            rows.append(row)
        header = ["Budget (depth)", "Margin depth", "Fixed @ same depth", "Margin acc.", "Margin - fixed [95% CI]"]
        if "agreement" in r["policies"]:
            header += ["Agreement acc.", "Agreement - fixed", "Agreement gain - margin gain"]
        write(out, f"table_matched_depth_{key}", header, rows,
              note + " Each rule is compared with a fixed exit at its own test mean depth. "
                     "* = dev depth more than 0.5 layers from the budget.")
    rows = [[n, *(f"{r['per_set'][n]['full']:.1f} / {r['per_set'][n]['fixed_L_star']:.1f}" for r in res.values())]
            for n in EVAL_SETS]
    write(out, "table_per_dataset", ["Eval set", *(f"{r['label']} full / layer {r['L_star']}" for r in res.values())], rows,
          "Test-row accuracy (%), mean over seeds.")
    if ablation:
        rows = [["Full depth", fmt(ablation["full"])], ["Fixed exit at each run's dev layer", fmt(ablation["fixed_L_star"])]]
        rows += [[f"Margin at budget {f:.2f}", fmt(c)] for f, c in ablation["margin_acc"].items() if f in TABLE_FRACTIONS]
        write(out, "table_no_agreement", ["no_agreement minus main (same seed, same questions)", "Points [95% CI]"], rows,
              "Single seed per arm: CIs cover question sampling, not training variance (see the main runs' seed range).")
    if cross:
        rows = [["Full depth", fmt(cross["full"])], ["Fixed exit at each model's dev layer", fmt(cross["fixed_L_star"])]]
        rows += [[f"Margin at budget {f:.2f}", fmt(c)] for f, c in cross["margin_acc"].items() if f in TABLE_FRACTIONS]
        write(out, "table_8b_vs_2b", ["8B minus 2B (same questions)", "Points [95% CI]"], rows,
              "Budgets are fractions of each model's own depth (28 vs 36 layers).")
    if comparison:
        rows = [[c["run"], c["metric"], f"{c['old']:.2f}", f"{c['new']:.2f}", f"{c['diff']:+.2f}", "MISMATCH" if c["flag"] else ""]
                for c in comparison]
        write(out, "comparison_to_saved", ["Run", "Metric", "Saved", "Rerun", "Diff", "Flag"], rows,
              "Rerun computed with the saved summaries' own procedure. Flag: |diff| > 0.5 points (or 0.5 layers).")


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items() if not str(k).startswith("_")}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", required=True, help="folder holding the runs (e.g. a download of the HF repo)")
    ap.add_argument("--download", action="store_true", help="first download predictions and configs from --repo")
    ap.add_argument("--repo", default=None)
    ap.add_argument("--out", default=str(RESULTS / "goldilocks"))
    ap.add_argument("--tolerance", type=float, default=0.5, help="points a fixed exit may lose and still 'match'")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--boot_seed", type=int, default=20270201)
    ap.add_argument("--no_compare", action="store_true", help="skip the comparison with the saved 2B summaries")
    args = ap.parse_args()
    if args.download:
        if not args.repo:
            raise SystemExit("--download needs --repo")
        download(args.repo, args.runs_dir)
    runs = load_runs(args.runs_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n_per_set = {n: len(runs[0]["test"][n][runs[0]["L"]]["pred"]) for n in EVAL_SETS}
    boot = Boot(n_per_set, args.n_boot, args.boot_seed)

    groups = {}
    for r in runs:
        groups.setdefault((r["model"], r["ablation"]), []).append(r)
    res = {}
    for (model, abl), rs in sorted(groups.items()):
        key = f"{model}_{abl}"
        label = f"{model.upper()}" + ("" if abl == "none" else f" {abl}") + f" ({len(rs)} seed{'s' * (len(rs) > 1)})"
        print(f"[analyze] {label}: {[r['name'] for r in rs]}", flush=True)
        res[key] = analyze_config(rs, boot, args.tolerance, label)

    ablation = cross = None
    if "2b_none" in res and "2b_no_agreement" in res:  # same seed on both arms
        seed = groups[("2b", "no_agreement")][0]["seed"]
        main_same = [r for r in groups[("2b", "none")] if r["seed"] == seed]
        if main_same:
            a = analyze_config(groups[("2b", "no_agreement")], boot, args.tolerance, "no_agreement")
            b = analyze_config(main_same, boot, args.tolerance, "main same seed")
            ablation = paired_diff(a, b, boot)
    if "2b_none" in res and "8b_none" in res:
        cross = paired_diff(res["8b_none"], res["2b_none"], boot)
    comparison = [] if args.no_compare else compare_saved(runs)

    make_tables(res, ablation, cross, comparison, out, args.tolerance, args.n_boot)
    v = verdicts(res, args.tolerance)
    if comparison:
        bad = [c for c in comparison if c["flag"]]
        v.append(f"[saved summaries] {len(bad)} of {len(comparison)} compared numbers differ by more than the tolerance"
                 + (": " + "; ".join(f"{c['run']} {c['metric']} {c['old']:.2f} -> {c['new']:.2f}" for c in bad[:10]) if bad else "."))
    (out / "verdicts.md").write_text("# Verdicts (generated)\n\n" + "\n".join(f"- {x}" for x in v) + "\n")
    json.dump(jsonable({"protocol": {"tolerance": args.tolerance, "n_boot": args.n_boot, "boot_seed": args.boot_seed,
                                     "dev_rows_per_set": N_DEV, "fractions": FRACTIONS, "tau_grid": [TAU_GRID[0], TAU_GRID[-1], 0.002]},
                        "inputs": [{"run": r["name"], "rows_file": r["rows_file"], "sha256": r["rows_sha256"]} for r in runs],
                        "results": res, "no_agreement_minus_main": ablation, "8b_minus_2b": cross,
                        "comparison_to_saved": comparison, "verdicts": v}),
              open(out / "analysis.json", "w"), indent=2)
    print("\n".join(v))
    print(f"[analyze] tables, verdicts.md and analysis.json in {out}")


if __name__ == "__main__":
    main()
