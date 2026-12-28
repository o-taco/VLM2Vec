"""Paper tables from analysis.json (analyze_goldilocks.py output); no number is typed by hand.

Table 2  Calibration: fixed-cut layer and fixed - full, and agreement gain - margin gain at each depth budget,
         with the layer and thresholds chosen on dev rows vs on held-out training-domain rows.
Table 3  Latency (main text): ms per question at batch 1 and 32, full depth vs fixed cut vs margin exit.
Table A  Latency (appendix): every set, batch size, rule and budget, with min-max over passes.
Table 4  Headroom (with --bounds, exit_bounds.py output): the label-free final-answer oracle's mean depth, each
         rule's accuracy at that depth, and the mean depth each rule needs to come within 0.5 of full depth.

    python early_exit_probe/make_paper_tables.py --analysis ../goldilocks_results/analysis_full/analysis.json \
        --out ../goldilocks_results/tables [--bounds ../goldilocks_results/exit_bounds/exit_bounds.json]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

MODELS = (("2b_none", "2B"), ("8b_none", "8B"))
BUDGETS = ("0.3", "0.4", "0.5", "0.6")
MAIN_LATENCY = (("2b_none", "A-OKVQA"), ("2b_none", "ImageNet-R"), ("8b_none", "A-OKVQA"), ("8b_none", "ImageNet-R"))
MAIN_BATCHES = ("1", "32")
MAIN_RULE = "margin@0.4"


def ci(c, nd=1):
    return f"{c['est']:+.{nd}f} [{c['lo']:+.{nd}f}, {c['hi']:+.{nd}f}]"


def tex_ci(c, nd=1):
    s = lambda v: f"{v:+.{nd}f}".replace("-", "$-$")
    return f"{s(c['est'])} {{\\scriptsize[{s(c['lo'])}, {s(c['hi'])}]}}"


def write(out, name, header, rows, caption, label, colspec, md_note, tex_header=None, size="small"):
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(r["md"]) + " |" for r in rows if "md" in r]
    (out / f"{name}.md").write_text("\n".join(md) + f"\n\n{md_note}\n", encoding="utf-8")
    head = tex_header or [" & ".join(header) + " \\\\"]
    tex = ["\\begin{table}[t]", "\\centering", f"\\{size}", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
           f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", *head, "\\midrule"]
    for r in rows:
        tex.append(r["tex"] if isinstance(r["tex"], str) else " & ".join(r["tex"]) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (out / f"{name}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def table_calibration(A, out):
    dev, trn = A["results"], A["results_training_domain_calibration"]
    header = ["", "2B, dev rows", "2B, training-domain rows", "8B, dev rows", "8B, training-domain rows"]
    rows = []
    cell = lambda r: (f"layer {r['L_star']}/{r['L']}", r["fixed_minus_full"])
    lay = [cell(src[k]) for k, _ in MODELS for src in (dev, trn)]
    rows.append({"md": ["Fixed cut: layer chosen"] + [x[0] for x in lay],
                 "tex": ["Fixed cut: layer chosen"] + [x[0] for x in lay]})
    rows.append({"md": ["Fixed cut: fixed $-$ full".replace("$-$", "-")] + [ci(x[1]) for x in lay],
                 "tex": ["Fixed cut: fixed $-$ full"] + [tex_ci(x[1]) for x in lay]})
    rows.append({"tex": "\\midrule"})
    rows.append({"tex": "\\multicolumn{5}{l}{\\emph{Agreement-head gain $-$ margin gain (both vs.\\ a fixed exit at "
                        "the same depth)}} \\\\"})
    notes = []
    for f in BUDGETS + ("tau0.90",):
        md, tex = [], []
        for k, _ in MODELS:
            for name, src in (("dev", dev), ("train", trn)):
                b = src[k]["budgets"].get(f)
                if b is None or "agreement_minus_margin_gain" not in b:
                    md.append("-"); tex.append("--"); continue
                unreach = not (b["margin"]["reachable"] and b["agreement"]["reachable"])
                mark = "†" if unreach else ""
                if unreach:
                    notes.append(f"{k} {name} {f}")
                md.append(ci(b["agreement_minus_margin_gain"]) + mark)
                tex.append(tex_ci(b["agreement_minus_margin_gain"]) + ("$^\\dagger$" if unreach else ""))
        lab = f"Budget {float(f):.2f}" if f != "tau0.90" else "Target $\\tau = 0.90$"
        rows.append({"md": [lab.replace("$\\tau = 0.90$", "tau = 0.90")] + md, "tex": [lab] + tex})
    cap = ("Choosing exits without eval-set data. Columns: layer and thresholds chosen on 200 dev rows per eval "
           "set, or on 2{,}000 held-out training-domain rows (A-OKVQA, ScienceQA, CUB-200) with no eval-set row "
           "used. All scores are on the same test rows; 95\\% paired bootstrap CIs. Negative values: the learned "
           "agreement head gains less than the free margin rule. $^\\dagger$Budget not matched within 0.5 layers "
           "on the calibration rows. The $\\tau$ target applies only to training-domain calibration.")
    note = ("Test rows only; 95% paired bootstrap CIs. † = budget not matched within 0.5 layers on the calibration "
            "rows. Negative = the agreement head gains less than margin.")
    th = ["& \\multicolumn{2}{c}{2B (28 layers)} & \\multicolumn{2}{c}{8B (36 layers)} \\\\",
          "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
          "Calibrated on & Dev rows & Training domain & Dev rows & Training domain \\\\"]
    write(out, "table2_calibration", header, rows, cap, "tab:calibration", "lcccc", note, tex_header=th)
    return notes


def lat_row(A, key, ds, bs, L_star):
    run = next(r for r in A["latency"] if r.startswith(key))
    s = A["latency"][run]["per_dataset"][ds]["by_batch_size"][bs]
    full, fixed = s["fixed_ms_per_q"][-1], s["fixed_ms_per_q"][L_star - 1]
    return s, full, fixed


def table_latency(A, out):
    header = ["Model", "Eval set (choices)", "Batch", "Full depth", "Fixed cut", "Margin exit",
              "Margin mean exit / batch halt"]
    rows, prev = [], None
    for key, ds in MAIN_LATENCY:
        L_star = A["results"][key]["L_star"]
        run = next(r for r in A["latency"] if r.startswith(key))
        L = A["latency"][run]["L"]
        k = A["latency"][run]["per_dataset"][ds]["n_choices"]
        if prev is not None and prev != key:
            rows.append({"tex": "\\midrule"})
        prev = key
        for bs in MAIN_BATCHES:
            s, full, fixed = lat_row(A, key, ds, bs, L_star)
            m = s["dynamic"][MAIN_RULE]
            pct = lambda v: f"{100 * (v / full - 1):+.0f}%"
            model = dict(MODELS)[key]
            md = [model, f"{ds} ({k})", bs, f"{full:.1f}", f"{fixed:.1f} ({pct(fixed)}, layer {L_star})",
                  f"{m['ms_per_q']:.1f} ({pct(m['ms_per_q'])})", f"{m['mean_exit_depth']:.1f} / {m['mean_halt_depth']:.1f} of {L}"]
            tp = lambda v: pct(v).replace("%", "\\%").replace("-", "$-$")
            tex = [model, f"{ds} ({k})", bs, f"{full:.1f}", f"{fixed:.1f} ({tp(fixed)})",
                   f"{m['ms_per_q']:.1f} ({tp(m['ms_per_q'])})", f"{m['mean_exit_depth']:.1f} / {m['mean_halt_depth']:.1f}"]
            rows.append({"md": md, "tex": tex})
    gpu = next(iter(A["latency"].values()))["gpu"]
    reps = next(iter(A["latency"].values())).get("repeats")
    lays = ", ".join(f"{dict(MODELS)[k]} layer {A['results'][k]['L_star']}/{A['results'][k]['L']}" for k, _ in MODELS)
    acc = "; ".join(f"{m}: margin {A['results'][k]['budgets']['0.4']['margin']['acc']['est']:.1f} vs fixed cut "
                    f"{A['results'][k]['fixed_L_star']['est']:.1f} vs full {A['results'][k]['full']['est']:.1f}"
                    for k, m in MODELS)
    cap = (f"Measured GPU time per question (ms), {gpu}, default power limit; median of {reps} timed passes over "
           "64 questions; LoRA merged; CPU preprocessing excluded. Fixed cut at the dev-chosen layer "
           f"({lays}). Margin exit at depth budget 0.40, thresholds from dev rows; a batch runs until its last "
           "question exits, so its cost follows the halt depth, not the mean exit depth. Percentages are relative "
           f"to full depth. Macro test accuracy over all 10 sets ({acc}) shows the margin exit's extra speed at batch 1 "
           "costs accuracy.")
    note = (f"{gpu}; median of {reps} passes; margin at budget 0.40. Halt depth = layer where the batch stops "
            f"(its slowest question). Accuracy, all 10 sets: {acc}.")
    th = ["Model & Eval set (choices) & Batch & Full & Fixed cut & Margin exit & Exit / halt depth \\\\"]
    write(out, "table3_latency", header, rows, cap, "tab:latency", "llrrrrr", note, tex_header=th)


def table_latency_appendix(A, out):
    header = ["Model", "Eval set", "Batch", "Full", "Fixed cut", "Rule", "Rule ms/q", "Mean exit / halt",
              "Fixed at mean exit"]
    rows = []
    import numpy as np
    for key, model in MODELS:
        L_star = A["results"][key]["L_star"]
        run = next(r for r in A["latency"] if r.startswith(key))
        for ds, d in A["latency"][run]["per_dataset"].items():
            for bs, s in d["by_batch_size"].items():
                if s.get("oom"):
                    rows.append({"md": [model, ds, bs, "out of memory"] + [""] * 5,
                                 "tex": [model, ds, bs, "\\multicolumn{6}{l}{out of memory}"]})
                    continue
                f = s["fixed_ms_per_q"]
                sp = s.get("fixed_ms_per_q_spread")
                rng = lambda x: f" ({x['min']:.1f}-{x['max']:.1f})" if x else ""
                for kk, dy in s["dynamic"].items():
                    at = float(np.interp(dy["mean_exit_depth"], np.arange(1, len(f) + 1), f))
                    md = [model, f"{ds} ({d['n_choices']})", bs, f"{f[-1]:.1f}{rng(sp[-1] if sp else None)}",
                          f"{f[L_star - 1]:.1f}{rng(sp[L_star - 1] if sp else None)}", kk,
                          f"{dy['ms_per_q']:.1f}{rng(dy.get('ms_per_q_spread'))}",
                          f"{dy['mean_exit_depth']:.1f} / {dy['mean_halt_depth']:.1f}", f"{at:.1f}"]
                    rows.append({"md": md, "tex": [re.sub(r"(\d)-(\d)", r"\1--\2", c) for c in md]})
    cap = ("Full latency results (ms per question; median and min--max over timed passes). ``Fixed at mean exit'': "
           "a fixed exit at the rule's mean exit depth, interpolated between measured layers; the gap to ``Rule "
           "ms/q'' is the cost of per-layer checking plus waiting for the slowest question in the batch.")
    write(out, "tableA_latency_full", header, rows, cap, "tab:latency-full", "lllrrlrrr",
          "Median (min-max) over passes. Fixed at mean exit = fixed exit at the rule's mean depth, interpolated.",
          size="scriptsize")


def table_headroom(B, out):
    R = B["results"]
    rs = [R[k] for k, _ in MODELS]
    header = ["", "2B (28 layers)", "8B (36 layers)"]
    fa = lambda r: r["final_answer_oracle"]
    dep = lambda c: f"{c['est']:.1f} [{c['lo']:.1f}, {c['hi']:.1f}]"
    rows = [{"md": ["Final-answer oracle: mean depth"] + [dep(fa(r)["depth"]) for r in rs],
             "tex": ["Final-answer oracle: mean depth"] + [dep(fa(r)["depth"]) for r in rs]},
            {"tex": "\\midrule"},
            {"tex": "\\multicolumn{3}{l}{\\emph{Accuracy $-$ full depth, at the oracle's mean depth}} \\\\"}]
    for name, key in (("Fixed exit", "fixed_minus_full"), ("Margin (free)", "margin_minus_full"),
                      ("Agreement head (learned)", "agreement_minus_full")):
        rows.append({"md": [f"At oracle depth: {name}"] + [ci(fa(r)[key]) for r in rs],
                     "tex": [name] + [tex_ci(fa(r)[key]) for r in rs]})
    rows += [{"tex": "\\midrule"},
             {"tex": "\\multicolumn{3}{l}{\\emph{Mean depth to come within 0.5 points of full depth (test curve)}} \\\\"}]
    for name, key in (("Final-answer oracle", None), ("Margin (free)", "margin"), ("Agreement head (learned)", "agreement"),
                      ("Fixed exit", "fixed")):
        vals = [f"{fa(r)['depth']['est']:.1f}" if key is None else r["depth_within_tol"][key] for r in rs]
        rows.append({"md": [f"Depth to full - 0.5: {name}"] + vals, "tex": [name] + vals})
    cap = ("Headroom for per-question exits. The final-answer oracle (label-free; it uses the full model's own "
           "answer, so it is a ceiling, not a method) exits each question at the first layer from which its answer stays the same "
           "through the last layer; it keeps full-depth accuracy by construction. At the oracle's mean depth, margin and the "
           "agreement head are interpolated between their budget points, the fixed exit along its layer curve. Test "
           "rows; 95\\% paired bootstrap CIs. Depths in the lower block are point estimates read off the test curves "
           "(post hoc); the dev-chosen fixed cut is layer 15 (2B) and 20 (8B).")
    note = ("Test rows; 95% paired bootstrap CIs. Lower block: point estimates from the test curves (post hoc). "
            "Post-protocol analysis (exit_bounds.py).")
    write(out, "table4_headroom", header, rows, cap, "tab:headroom", "lcc", note)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bounds", default=None, help="exit_bounds.json from exit_bounds.py (adds Table 4)")
    args = ap.parse_args()
    A = json.load(open(args.analysis))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    notes = table_calibration(A, out)
    table_latency(A, out)
    table_latency_appendix(A, out)
    if args.bounds:
        table_headroom(json.load(open(args.bounds)), out)
        print("[tables] wrote table4_headroom")
    if notes:
        print("[tables] budgets marked † (not matched on calibration rows):", ", ".join(notes))
    print(f"[tables] wrote table2_calibration, table3_latency, tableA_latency_full (.tex, .md) to {out}")


if __name__ == "__main__":
    main()
