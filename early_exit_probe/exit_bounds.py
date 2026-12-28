"""Exit-rule headroom (added after the locked protocol; reported as a post-protocol analysis).

Uses only the saved per-layer predictions (routing_diagnosis_rows.pt); no GPU. Same SHA-256 dev/test split,
macro accuracy over the 10 eval sets, paired set-stratified bootstrap and depth-matched fixed exit
(interpolated fixed-layer curve at the rule's own test mean depth) as analyze_goldilocks.py.

Definitions (fixed before this script was first run):

  Oracle (label-aware upper bound). Each test question i has e_i, the earliest layer whose prediction is
  correct (none if it is never correct). At a mean-depth budget B, the most questions any exit rule using
  these answer heads can get right is found greedily: questions are taken in order of e_i (smallest first)
  and exit at e_i while the mean depth stays <= B; every other question exits at layer 1 (wrong). The oracle
  sees test labels, so it is a ceiling, not a method. (First definition; see the change below.)

  Final-answer oracle (label-free ceiling for routers that imitate the full model). Each question exits at
  the earliest layer from which its prediction equals the full-depth prediction at every later layer.
  Accuracy equals full-depth accuracy by construction; reported: its mean depth.

  Patience (PABEE, Zhou et al. 2020; training-free). Exit at the first layer d at which the predicted answer
  has been the same for the last k+1 layers (d-k..d); otherwise at the last layer. Our answer heads were not
  trained with PABEE's loss; only the exit rule is borrowed. For each budget, k is the integer whose DEV mean
  depth is closest to the budget (reachable if within 0.5 layers, as for margin), then applied to test rows.
  Reported: gain over the depth-matched fixed exit, and patience gain minus margin gain (each against its own
  depth-matched fixed exit), like agreement-minus-margin in the main analysis.

Change after the first run (stated, not hidden): the label-aware oracle reaches its ceiling by mean depth ~4
(early layers are often right by chance, e.g. on 2-choice sets), so at every budget it says only "~82 is
possible", which bounds nothing useful. It is kept as one unbudgeted line. The comparison now uses the
final-answer oracle: at its mean depth D*, the margin rule's (and agreement head's) accuracy is interpolated
between its test (depth, accuracy) points over the budgets, per bootstrap replicate; the fixed exit's from
the fixed-layer curve; each is compared with full-depth accuracy.

  Batched halt depth (descriptive). A batch runs until its last question exits. Questions of one eval set
  are shuffled into batches of b (seeded); halt depth = the batch's largest exit layer, averaged over
  batches, 50 shuffles, and the 10 sets. Computed for the final-answer oracle and for margin and agreement
  at budget 0.40.

    python early_exit_probe/exit_bounds.py --runs_dir ../goldilocks_results/hub --out ../goldilocks_results/exit_bounds
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from early_exit_probe.analyze_goldilocks import (EVAL_SETS, FRACTIONS, TABLE_FRACTIONS, Boot, ci, first_within,
                                                 fit_budgets, fmt, interp_rows, jsonable, load_runs, macro_static,
                                                 md_table)

CONFIGS = (("2B (3 seeds)", "2b", "none"), ("8B (1 seed)", "8b", "none"), ("2B no_agreement (1 seed)", "2b", "no_agreement"))
BATCHES = (1, 8, 32)
HALT_SHUFFLES = 50
HALT_SEED = 20270201


def stack(rows, key, L):
    return np.stack([rows[d][key] for d in range(1, L + 1)])          # (L, n)


def earliest_correct(rows, L):
    C = stack(rows, "correct", L)
    return np.where(C.any(0), C.argmax(0) + 1, np.inf)


def final_answer_exit(rows, L):
    """Earliest layer from which the prediction equals the last layer's at every later layer."""
    P = stack(rows, "pred", L)
    same = P == P[-1]                                                   # (L, n)
    ok_from = np.flip(np.cumprod(np.flip(same, 0), 0), 0).astype(bool)  # same at d..L
    return L - ok_from.sum(0) + 1


def patience_route(rows, L, k):
    P = stack(rows, "pred", L)
    C = stack(rows, "correct", L)
    run = np.zeros_like(P, dtype=int)                                   # layers the answer has stayed the same
    for d in range(1, L):
        run[d] = np.where(P[d] == P[d - 1], run[d - 1] + 1, 0)
    hit = run >= k
    hit[-1] = True
    exit_idx = hit.argmax(0)
    return exit_idx + 1.0, C[exit_idx, np.arange(P.shape[1])]


def fit_patience(run):
    L = run["L"]
    dev_depth = {k: float(np.mean([patience_route(run["dev"][n], L, k)[0].mean() for n in EVAL_SETS]))
                 for k in range(0, L)}
    out = {}
    for f in FRACTIONS:
        target = f * L
        k = min(dev_depth, key=lambda k: (abs(dev_depth[k] - target), k))
        ex = {n: patience_route(run["test"][n], L, k) for n in EVAL_SETS}
        out[f] = {"k": k, "dev_depth": dev_depth[k], "reachable": abs(dev_depth[k] - target) <= 0.5,
                  "exit_depth": {n: e for n, (e, _) in ex.items()}, "correct": {n: c for n, (_, c) in ex.items()}}
    return out, dev_depth


def halt_depth(exit_by_set, b, seed=HALT_SEED):
    """Mean over sets of the mean (over batches and shuffles) largest exit layer in a batch of b."""
    rng = np.random.default_rng(seed)
    per_set = []
    for n in EVAL_SETS:
        x = np.asarray(exit_by_set[n], float)
        m = len(x) // b * b
        per_set.append(np.mean([rng.permutation(x)[:m].reshape(-1, b).max(1).mean() for _ in range(HALT_SHUFFLES)]))
    return float(np.mean(per_set))


def interp_curve(depths, accs, at):
    """depths, accs: (n_points, R+1); at: (R+1,) -> accuracy at depth `at` per replicate (NaN outside)."""
    out = np.empty(depths.shape[1])
    for j in range(depths.shape[1]):
        o = np.argsort(depths[:, j])
        out[j] = np.interp(at[j], depths[o, j], accs[o, j], left=np.nan, right=np.nan)
    return out


def per_run(run, boot):
    L = run["L"]
    static = 100 * boot.macro({n: stack(run["test"][n], "correct", L) for n in EVAL_SETS})   # (L, R+1)

    def scored(exit_depth, correct):
        acc, depth = 100 * boot.macro(correct), boot.macro(exit_depth)
        return {"acc": acc, "depth": depth, "gain": acc - interp_rows(static, depth)}

    out = {"static": static, "rules": {}, "exits_0.40": {}, "patience": {}}
    for policy in ("margin", "agreement"):
        fit = fit_budgets(run, policy)
        if fit is None:
            continue
        out["rules"][policy] = {f: scored(fit[f]["exit_depth"], fit[f]["correct"]) for f in FRACTIONS}
        out["exits_0.40"][policy] = fit[0.40]["exit_depth"]
        if policy == "margin":
            out["margin_reachable"] = {f: fit[f]["reachable"] for f in FRACTIONS}
    pat, out["patience_dev_depth"] = fit_patience(run)
    for f in FRACTIONS:
        out["patience"][f] = {**scored(pat[f]["exit_depth"], pat[f]["correct"]), "k": pat[f]["k"],
                              "reachable": pat[f]["reachable"]}
    # label-aware ceiling, unbudgeted
    e = {n: earliest_correct(run["test"][n], L) for n in EVAL_SETS}
    out["oracle_any"] = {"acc": 100 * boot.macro({n: np.isfinite(e[n]) for n in EVAL_SETS}),
                         "depth": boot.macro({n: np.where(np.isfinite(e[n]), e[n], 1.0) for n in EVAL_SETS}),
                         "never_correct_pct": float(100 * np.mean(~np.isfinite(np.concatenate(list(e.values())))))}
    # label-free final-answer oracle, and the other rules at its depth
    fa = {n: final_answer_exit(run["test"][n], L).astype(float) for n in EVAL_SETS}
    D = boot.macro(fa)
    out["fa_depth"] = D
    out["at_fa_depth"] = {"fixed": interp_rows(static, D)}
    for policy, rule in out["rules"].items():
        out["at_fa_depth"][policy] = interp_curve(np.stack([rule[f]["depth"] for f in FRACTIONS]),
                                                  np.stack([rule[f]["acc"] for f in FRACTIONS]), D)
    out["halt"] = {"final-answer oracle": {b: halt_depth(fa, b) for b in BATCHES}}
    for policy, ex in out["exits_0.40"].items():
        out["halt"][f"{policy} @0.40"] = {b: halt_depth(ex, b) for b in BATCHES}
    return out


def depth_within_tol(depths, accs, full, tol):
    """Smallest mean depth (interpolated between budget points) at which a rule comes within tol of full."""
    o = np.argsort(depths)
    d, a = depths[o], accs[o]
    ok = np.nonzero(a >= full - tol)[0]
    if len(ok) == 0:
        return f"not within {tol} up to depth {d[-1]:.1f}"
    if ok[0] == 0:
        return f"<= {d[0]:.1f}"
    i = ok[0]
    t = (full - tol - a[i - 1]) / (a[i] - a[i - 1])
    return f"{d[i - 1] + t * (d[i] - d[i - 1]):.1f}"


def analyze(runs, boot, tol, label):
    L = runs[0]["L"]
    L_star = first_within(np.mean([macro_static(r["dev"], L) for r in runs], axis=0), tol)
    st = [per_run(r, boot) for r in runs]
    mean = lambda get: np.mean([get(s) for s in st], axis=0)
    static = mean(lambda s: s["static"])
    full = static[L - 1]
    policies = [p for p in ("margin", "agreement") if all(p in s["rules"] for s in st)]
    res = {"label": label, "L": L, "L_star": L_star, "full": ci(full), "fixed_L_star": ci(static[L_star - 1]),
           "policies": policies,
           "oracle_any": {"acc": ci(mean(lambda s: s["oracle_any"]["acc"])),
                          "depth": ci(mean(lambda s: s["oracle_any"]["depth"])),
                          "never_correct_pct": float(np.mean([s["oracle_any"]["never_correct_pct"] for s in st]))},
           "final_answer_oracle": {"depth": ci(mean(lambda s: s["fa_depth"])),
                                   "fixed_minus_full": ci(mean(lambda s: s["at_fa_depth"]["fixed"]) - full)},
           "depth_within_tol": {}, "budgets": {},
           "patience_k_per_seed": {f: [s["patience"][f]["k"] for s in st] for f in FRACTIONS},
           "patience_dev_curve_seed0": st[0]["patience_dev_depth"],
           "halt_depth": {k: {b: float(np.mean([s["halt"][k][b] for s in st])) for b in BATCHES}
                          for k in st[0]["halt"] if all(k in s["halt"] for s in st)}}
    for p in policies:
        res["final_answer_oracle"][p + "_minus_full"] = ci(mean(lambda s: s["at_fa_depth"][p]) - full)
        d = np.array([mean(lambda s: s["rules"][p][f]["depth"])[0] for f in FRACTIONS])
        a = np.array([mean(lambda s: s["rules"][p][f]["acc"])[0] for f in FRACTIONS])
        res["depth_within_tol"][p] = depth_within_tol(d, a, full[0], tol)
    res["depth_within_tol"]["fixed"] = str(first_within(static[:, 0], tol))
    for f in FRACTIONS:
        m = {k: mean(lambda s: s["rules"]["margin"][f][k]) for k in ("acc", "depth", "gain")}
        pt = {k: mean(lambda s: s["patience"][f][k]) for k in ("acc", "depth", "gain")}
        res["budgets"][f] = {"margin": {k: ci(v) for k, v in m.items()}, "patience": {k: ci(v) for k, v in pt.items()},
                             "margin_reachable": all(s["margin_reachable"][f] for s in st),
                             "patience_reachable": all(s["patience"][f]["reachable"] for s in st),
                             "patience_minus_margin_gain": ci(pt["gain"] - m["gain"])}
    return res


def verdicts(r):
    v, L = [], r["L"]
    oa, fa = r["oracle_any"], r["final_answer_oracle"]
    v.append(f"[{r['label']}] Label-aware ceiling (too loose to use): {oa['acc']['est']:.1f} accuracy by mean depth "
             f"{oa['depth']['est']:.1f} of {L} (full depth {r['full']['est']:.1f}); {oa['never_correct_pct']:.1f}% of "
             f"test questions are wrong at every layer.")
    parts = [f"fixed exit {fmt(fa['fixed_minus_full'])}"] + [f"{p} {fmt(fa[p + '_minus_full'])}" for p in r["policies"]]
    v.append(f"[{r['label']}] Final-answer oracle (label-free) reproduces full depth at mean depth "
             f"{fmt(fa['depth'], signed=False)} of {L}. At that depth, accuracy minus full depth: " + "; ".join(parts) + ".")
    v.append(f"[{r['label']}] Mean depth needed to come within 0.5 of full depth: "
             + "; ".join(f"{k} {x}" for k, x in r["depth_within_tol"].items())
             + f" (test curve, point estimates; the dev-chosen fixed cut is layer {r['L_star']}).")
    h = r["halt_depth"]
    v.append(f"[{r['label']}] Batched halt depth (largest exit in the batch) at batch " + "/".join(map(str, BATCHES)) + ": "
             + "; ".join(f"{k} " + "/".join(f"{h[k][b]:.1f}" for b in BATCHES) for k in h)
             + f" (fixed cut: {r['L_star']} at any batch size).")
    pw = [f for f in FRACTIONS if r["budgets"][f]["margin_reachable"]]
    better = [f for f in pw if r["budgets"][f]["patience_minus_margin_gain"]["lo"] > 0]
    worse = [f for f in pw if r["budgets"][f]["patience_minus_margin_gain"]["hi"] < 0]
    v.append(f"[{r['label']}] Patience minus margin (each vs its own depth-matched fixed exit), budgets where margin is "
             f"matched: margin better at {worse or 'none'}, patience better at {better or 'none'}, "
             f"unclear at {[f for f in pw if f not in better + worse] or 'none'}.")
    if better:
        v.append(f"[{r['label']}] AGAINST 'margin is the best simple rule': patience beats margin at {better}.")
    return v


def tables(res, out, n_boot):
    note = (f"Test rows only; 95% paired bootstrap CIs ({n_boot} resamples, stratified by eval set). Gains are against "
            "the fixed exit at the rule's own test mean depth. Patience k chosen on dev rows (integer k, so the dev depth "
            "can miss the budget; \u2020 = not within 0.5 layers; the depth-matched comparison is still valid).")
    md = ["# Exit-rule headroom (generated by exit_bounds.py)\n", note + "\n"]
    dag = lambda ok: "" if ok else " \u2020"
    for r in res.values():
        rows = []
        for f in TABLE_FRACTIONS:
            b = r["budgets"][f]
            rows.append([f"{f:.2f}", f"{b['margin']['depth']['est']:.1f}" + dag(b["margin_reachable"]), fmt(b["margin"]["gain"]),
                         f"k={r['patience_k_per_seed'][f]}, {b['patience']['depth']['est']:.1f}" + dag(b["patience_reachable"]),
                         fmt(b["patience"]["gain"]), fmt(b["patience_minus_margin_gain"])])
        fa, oa, h = r["final_answer_oracle"], r["oracle_any"], r["halt_depth"]
        md += [f"## {r['label']}\n",
               f"Full depth {fmt(r['full'], signed=False)}; dev-chosen fixed cut layer {r['L_star']}/{r['L']}: "
               f"{fmt(r['fixed_L_star'], signed=False)}.\n",
               "### Patience vs margin\n",
               md_table(["Budget", "Margin depth", "Margin gain", "Patience k, depth", "Patience gain", "Patience - margin"], rows),
               f"\n### Headroom: final-answer oracle at mean depth {fmt(fa['depth'], signed=False)}\n",
               md_table(["Rule at that depth", "Accuracy - full depth"],
                        [["Final-answer oracle (label-free)", "0 (by construction)"],
                         ["Fixed exit (interpolated)", fmt(fa["fixed_minus_full"])]]
                        + [[p, fmt(fa[p + "_minus_full"])] for p in r["policies"]]),
               "\nMean depth to come within 0.5 of full: " + "; ".join(f"{k} {x}" for k, x in r["depth_within_tol"].items()) + ".\n",
               "### Batched halt depth (largest exit layer in the batch)\n",
               md_table(["Rule"] + [f"batch {b}" for b in BATCHES],
                        [[k] + [f"{h[k][b]:.1f}" for b in BATCHES] for k in h]
                        + [["fixed cut"] + [str(r["L_star"])] * len(BATCHES)]),
               f"\nLabel-aware ceiling (too loose to use): {fmt(oa['acc'], signed=False)} by depth "
               f"{fmt(oa['depth'], signed=False)}; {oa['never_correct_pct']:.1f}% of questions wrong at every layer.\n"]
    (out / "exit_bounds.md").write_text("\n".join(md), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tolerance", type=float, default=0.5)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--boot_seed", type=int, default=20270201)
    args = ap.parse_args()
    runs = load_runs(args.runs_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    boot = Boot({n: len(runs[0]["test"][n][runs[0]["L"]]["pred"]) for n in EVAL_SETS}, args.n_boot, args.boot_seed)
    res = {}
    for label, model, abl in CONFIGS:
        rs = [r for r in runs if r["model"] == model and r["ablation"] == abl]
        if rs:
            print(f"[bounds] {label}: {[r['name'] for r in rs]}", flush=True)
            res[f"{model}_{abl}"] = analyze(rs, boot, args.tolerance, label)
    v = [x for r in res.values() for x in verdicts(r)]
    tables(res, out, args.n_boot)
    (out / "verdicts.md").write_text("# Exit-bounds verdicts (generated)\n\n" + "\n".join(f"- {x}" for x in v) + "\n",
                                     encoding="utf-8")
    json.dump(jsonable({"results": res, "verdicts": v, "n_boot": args.n_boot, "boot_seed": args.boot_seed,
                        "halt": {"shuffles": HALT_SHUFFLES, "seed": HALT_SEED, "batches": BATCHES}}),
              open(out / "exit_bounds.json", "w"), indent=2)
    print("\n".join(v))


if __name__ == "__main__":
    main()
