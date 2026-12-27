"""Measured GPU time per question at batch sizes 1, 8 and 32 (reviewers asked for real latency
and throughput, not only layer counts or FLOP estimates).

For each eval set and batch size, on the same questions:
  fixed@d   the decoder really stops after layer d (a forward hook raises), for every d = 1..L;
            d = L is full depth
  dynamic   per-question exits (top-two margin, agreement head) with the cutoffs fitted on the
            dev rows of routing_diagnosis_rows.pt, exactly as analyze_goldilocks.py fits them,
            at depth budgets --fractions. A batch keeps running until every question in it has
            exited (no batch compaction), so a batch costs its slowest question; questions that
            exit earlier keep their earlier answer.
Timings are CUDA-synchronized wall clock of the model call with LoRA merged into the weights.
CPU preprocessing (processor and tokenization) is timed separately and reported, not folded in.
Every dynamic and full-depth prediction of the first batch is checked against an offline
replay from output_hidden_states on the same batch; the match rate is recorded.

--repeats R times every setting R times. Within each pass the settings of a batch are timed in a
shuffled order (fixed seed), so slow drift such as power or thermal throttling does not always land
on the same depths. Reported ms/q is the median over passes, with each pass's value and the min/max
kept. GPU power, clocks and throttle reasons (nvidia-smi) are recorded before and after each set.
An older single-pass file is kept as latency_batched_single_pass.json.

Output: <checkpoint>/latency_batched.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("EARLY_EXIT_IMAGE_SIZE", "336")  # as in training; before batching is imported
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from early_exit_probe.analyze_goldilocks import SCORE, closest, split_dev_test, sweep_cutoffs
from early_exit_probe.batching import collate, extract_depth_concats
from early_exit_probe.inference import checkpoint_model_id, load_checkpoint, probe_for_checkpoint
from early_exit_probe.latency import load_dataset
from early_exit_probe.model import load_backbone, load_processor
from early_exit_probe.routing_baselines import to_numpy

OUT_FILE = "latency_batched.json"
OLD_FILE = "latency_batched_single_pass.json"
NVSMI = ("power.draw,power.limit,enforced.power.limit,clocks.sm,clocks.max.sm,temperature.gpu,"
         "clocks_throttle_reasons.active")


def gpu_state():
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={NVSMI}", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        return dict(zip(NVSMI.split(","), (v.strip() for v in out.splitlines()[0].split(",")))) if out else None
    except Exception as e:  # never fail a timing run over a monitoring query
        return {"error": repr(e)}


def spread(per_pass):
    return {"median": statistics.median(per_pass), "min": min(per_pass), "max": max(per_pass),
            "per_pass": per_pass}


class Halt(Exception):
    pass


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def head_outputs(probe, h, pos, d):
    """h: (B, T, H) output of layer d; pos: (B, K) candidate end-token positions."""
    rows = torch.arange(h.size(0), device=h.device).unsqueeze(1)
    hc = h[rows, pos]                                               # (B, K, H)
    x = torch.cat([hc, hc[:, -1:].expand_as(hc)], dim=-1)
    logits, z = probe(x, d)
    pred = logits.argmax(dim=-1)
    top2 = logits.float().softmax(dim=-1).topk(min(2, logits.size(-1)), dim=-1).values
    margin = top2[:, 0] - (top2[:, 1] if top2.size(-1) > 1 else 0)
    return pred, {"answer_margin": margin,
                  "agreement_prob": torch.sigmoid(probe.agreement_logits_for_predicted(z, pred)),
                  "answer_maxprob": top2[:, 0]}


class Runner:
    def __init__(self, model, probe, L):
        self.model, self.probe, self.L = model, probe, L
        self.mode = None
        for d, layer in enumerate(model.model.language_model.layers[:L], start=1):
            layer.register_forward_hook(self._hook(d))

    def _hook(self, d):
        def hook(module, args, output):
            if self.mode == "off":   # offline replay: let the forward run to the end
                return
            h = output[0] if isinstance(output, tuple) else output
            if self.mode == "fixed":
                if d == self.stop:
                    self.pred, _ = head_outputs(self.probe, h, self.pos, d)
                    self.depth = torch.full_like(self.pred, d)
                    raise Halt
                return
            cut = self.cutoffs.get(d)
            if d < self.L and cut is None:
                return
            pred, scores = head_outputs(self.probe, h, self.pos, d)
            go = self.remaining if d == self.L else self.remaining & (scores[self.score] >= cut)
            self.pred[go], self.depth[go] = pred[go], d
            self.remaining &= ~go
            if d == self.L or not bool(self.remaining.any()):   # the host sync is part of the real cost
                raise Halt
        return hook

    @torch.no_grad()
    def __call__(self, batch, pos, mode, stop=None, score=None, cutoffs=None):
        n = pos.size(0)
        self.mode, self.stop, self.pos, self.score, self.cutoffs = mode, stop, pos, score, cutoffs or {}
        self.pred = torch.zeros(n, dtype=torch.long, device=pos.device)
        self.depth = torch.full((n,), self.L, dtype=torch.long, device=pos.device)
        self.remaining = torch.ones(n, dtype=torch.bool, device=pos.device)
        sync()
        t0 = time.perf_counter()
        try:
            self.model(**batch, use_cache=False, return_dict=True, logits_to_keep=1)
            raise RuntimeError("forward finished without halting")
        except Halt:
            sync()
            return 1e3 * (time.perf_counter() - t0), self.pred.cpu(), self.depth.cpu()


@torch.no_grad()
def offline(model, probe, batch, pos_list, L, score, cutoffs):
    """Replay from output_hidden_states: (prediction at L, routed prediction, routed depth)."""
    device = next(probe.parameters()).device
    x = extract_depth_concats(model, batch, pos_list, device, depths=list(range(1, L + 1)))
    n = len(pos_list)
    pred_r, depth_r = torch.zeros(n, dtype=torch.long), torch.full((n,), L)
    remaining = torch.ones(n, dtype=torch.bool)
    for d in range(1, L + 1):
        logits, z = probe(x[d], d)
        pred = logits.argmax(dim=-1)
        if d == L:
            final = pred.cpu()
            go = remaining
        else:
            if cutoffs.get(d) is None:
                continue
            top2 = logits.float().softmax(dim=-1).topk(min(2, logits.size(-1)), dim=-1).values
            s = {"answer_margin": top2[:, 0] - (top2[:, 1] if top2.size(-1) > 1 else 0),
                 "agreement_prob": torch.sigmoid(probe.agreement_logits_for_predicted(z, pred)),
                 "answer_maxprob": top2[:, 0]}[score].cpu()
            go = remaining & (s >= cutoffs[d])
        pred_r[go], depth_r[go] = pred.cpu()[go], d
        remaining &= ~go
    return final, pred_r, depth_r


def fit_cutoffs(rows_path, policies, fractions):
    L, dev, _ = split_dev_test(to_numpy(torch.load(rows_path, weights_only=True)))
    out = {}
    for p in policies:
        sweep = sweep_cutoffs(dev, SCORE[p])
        for f in fractions:
            tau, dev_depth, cut = closest(sweep, f * L)
            out[(p, f)] = {"tau": tau, "dev_depth": dev_depth, "cutoffs": {int(d): c for d, c in cut.items()}}
    return L, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--datasets", nargs="+", default=["A-OKVQA", "ImageNet-R"],
                    help="sets with one candidate count each (4 and 200 by default), so batches need no regrouping")
    ap.add_argument("--rows", type=int, default=64, help="timed questions per set and batch size")
    ap.add_argument("--batch_sizes", nargs="+", type=int, default=[1, 8, 32])
    ap.add_argument("--policies", nargs="+", default=["margin", "agreement"], choices=list(SCORE))
    ap.add_argument("--fractions", nargs="+", type=float, default=[0.40, 0.50])
    ap.add_argument("--warmup", type=int, default=2, help="untimed full-depth passes before the first pass")
    ap.add_argument("--repeats", type=int, default=3, help="timed passes over every setting; median reported")
    ap.add_argument("--seed", type=int, default=20270201, help="seed for the shuffled timing order")
    args = ap.parse_args()

    ckpt = Path(args.checkpoint)
    manifest = ckpt.parent / "pool_manifest.json"  # timing at another image size would time a different input
    trained = json.load(open(manifest)).get("image_size") if manifest.exists() else None
    if trained is not None and os.environ.get("EARLY_EXIT_IMAGE_SIZE") != str(trained):
        raise SystemExit(f"trained with EARLY_EXIT_IMAGE_SIZE={trained}, but it is "
                         f"{os.environ.get('EARLY_EXIT_IMAGE_SIZE')!r} here; export the same value")
    L, fits = fit_cutoffs(ckpt / "routing_diagnosis_rows.pt", args.policies, args.fractions)
    model_id = checkpoint_model_id(ckpt)
    processor = load_processor(model_id)
    processor.tokenizer.padding_side = "left"
    backbone = load_backbone(lora=True, model_id=model_id).cuda().eval()
    probe, depths = probe_for_checkpoint(ckpt)
    probe = probe.cuda().eval()
    load_checkpoint(backbone, probe, ckpt)
    assert max(depths) == L, (depths, L)
    model = backbone.merge_and_unload().eval()
    runner = Runner(model, probe, L)
    dev = next(probe.parameters()).device

    res = {"gpu": torch.cuda.get_device_name(), "model_id": model_id, "checkpoint": str(ckpt), "L": L,
           "rows_per_batch_size": args.rows, "torch": torch.__version__,
           "image_size": os.environ.get("EARLY_EXIT_IMAGE_SIZE"),
           "cutoffs": {f"{p}@{f}": v for (p, f), v in fits.items()}, "per_dataset": {}}
    out_path = ckpt / OUT_FILE
    if out_path.exists() and "repeats" not in json.load(open(out_path)):
        out_path.rename(ckpt / OLD_FILE)  # keep the earlier single-pass measurement
        print(f"[latency] kept the earlier single-pass file as {ckpt / OLD_FILE}", flush=True)
    res["repeats"], res["order_seed"] = args.repeats, args.seed
    keys = [f"{p}@{f}" for (p, f) in fits]
    for name in args.datasets:
        examples = load_dataset(name, args.rows)
        k = {len(ex.choices) for ex in examples}
        assert len(k) == 1, f"{name} mixes candidate counts {k}; pick sets with one count"
        k = next(iter(k))
        per_bs = {}
        gpu_before = gpu_state()
        for bs in args.batch_sizes:
            groups = [examples[i:i + bs] for i in range(0, len(examples) - bs + 1, bs)]
            n = bs * len(groups)
            cpu_ms, prepared = [], []
            for exs in groups:  # CPU preprocessing once; reused by every pass
                t0 = time.perf_counter()
                batch, pos_list, _ = collate(exs, processor)
                cpu_ms.append(1e3 * (time.perf_counter() - t0))
                prepared.append((batch, pos_list))
            fixed_pass = {d: [] for d in range(1, L + 1)}       # per pass: ms per question
            dyn_pass = {kk: [] for kk in keys}
            dyn = {kk: {"exit_depth": [], "halt_depth": []} for kk in keys}
            offline_match, depth_consistent = {}, True
            try:
                for rep in range(args.repeats):
                    f_tot = {d: 0.0 for d in fixed_pass}
                    d_tot = {kk: 0.0 for kk in keys}
                    for b, (batch_cpu, pos_list) in enumerate(prepared):
                        batch = {kk: (v.to(dev) if torch.is_tensor(v) else v) for kk, v in batch_cpu.items()}
                        pos = torch.tensor(pos_list, device=dev, dtype=torch.long)
                        if rep == 0 and b == 0:
                            for _ in range(args.warmup):
                                runner(batch, pos, "fixed", stop=L)
                        jobs = [("fixed", d) for d in range(1, L + 1)] + [("dynamic", kk) for kk in keys]
                        random.Random(args.seed + 1000 * rep + b).shuffle(jobs)
                        full_pred, dyn_out = None, {}
                        for kind, what in jobs:
                            if kind == "fixed":
                                ms, pred, _ = runner(batch, pos, "fixed", stop=what)
                                f_tot[what] += ms
                                if what == L:
                                    full_pred = pred
                            else:
                                p, f = what.split("@")
                                fit = fits[(p, float(f))]
                                ms, pred, depth = runner(batch, pos, "dynamic", score=SCORE[p], cutoffs=fit["cutoffs"])
                                d_tot[what] += ms
                                dyn_out[what] = (pred, depth)
                        for kk, (pred, depth) in dyn_out.items():
                            if rep == 0:
                                dyn[kk]["exit_depth"] += depth.tolist()
                                dyn[kk]["halt_depth"].append(int(depth.max()))
                            if rep == 0 and b == 0:  # same batch replayed offline
                                p, f = kk.split("@")
                                runner.mode = "off"
                                final, pred_r, depth_r = offline(model, probe, batch, pos_list, L, SCORE[p],
                                                                 fits[(p, float(f))]["cutoffs"])
                                offline_match[kk] = {"full_pred": float((final == full_pred).float().mean()),
                                                     "routed_pred": float((pred_r == pred).float().mean()),
                                                     "routed_depth": float((depth_r == depth).float().mean())}
                            if rep > 0:  # exits are deterministic; check every pass agrees with pass 0
                                ref = dyn[kk]["exit_depth"][b * bs:(b + 1) * bs]
                                depth_consistent &= depth.tolist() == ref
                    for d in fixed_pass:
                        fixed_pass[d].append(f_tot[d] / n)
                    for kk in keys:
                        dyn_pass[kk].append(d_tot[kk] / n)
                    print(f"[latency] {name} K={k} bs={bs} pass {rep + 1}/{args.repeats}: full "
                          f"{fixed_pass[L][-1]:.1f}ms/q fixed@{L // 2} {fixed_pass[L // 2][-1]:.1f}ms/q", flush=True)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                per_bs[str(bs)] = {"oom": True}
                print(f"[latency] {name} bs={bs}: out of memory, skipped", flush=True)
                continue
            s = {"n_rows": n, "cpu_ms_per_q": sum(cpu_ms) / n,
                 "fixed_ms_per_q": [statistics.median(fixed_pass[d]) for d in range(1, L + 1)],
                 "fixed_ms_per_q_spread": [spread(fixed_pass[d]) for d in range(1, L + 1)],
                 "exit_depths_same_every_pass": depth_consistent, "dynamic": {}}
            for kk in keys:
                s["dynamic"][kk] = {"ms_per_q": statistics.median(dyn_pass[kk]), "ms_per_q_spread": spread(dyn_pass[kk]),
                                    "mean_exit_depth": statistics.fmean(dyn[kk]["exit_depth"]),
                                    "mean_halt_depth": statistics.fmean(dyn[kk]["halt_depth"]),
                                    "offline_match": offline_match.get(kk)}
            per_bs[str(bs)] = s
            line = "  ".join(f"{kk} {v['ms_per_q']:.1f}ms (exit {v['mean_exit_depth']:.1f}, halt {v['mean_halt_depth']:.1f})"
                             for kk, v in s["dynamic"].items())
            print(f"[latency] {name} K={k} bs={bs} median of {args.repeats}: full {s['fixed_ms_per_q'][-1]:.1f}ms/q  "
                  f"fixed@{L // 2} {s['fixed_ms_per_q'][L // 2 - 1]:.1f}ms/q  {line}", flush=True)
        res["per_dataset"][name] = {"n_choices": len(examples[0].choices), "by_batch_size": per_bs,
                                    "gpu_before": gpu_before, "gpu_after": gpu_state()}
        json.dump(res, open(out_path, "w"), indent=2)
    res["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
    json.dump(res, open(out_path, "w"), indent=2)
    print(f"[latency] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
