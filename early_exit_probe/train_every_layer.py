"""The paper's every-layer joint recipe (Secs. 3.2-3.3, 4 "Training"; Appendix A), for
reproducing the Qwen3-VL-2B row on this box (--model 8b runs the same recipe on Qwen3-VL-8B).

- FiLMTrunkProbe (input LN, FiLM inside both 512-wide hidden layers) on decoder LoRA
  (q/k/v/o, rank 64, alpha 128, dropout 0.05).
- One fixed, ordered pool with Table 3's per-domain role counts. Answer-fit rows minimize
  mean_d CE(s_d, y) over all D depths. Agreement-fit rows never see their label: they minimize
  mean_{d<D} BCE(a_d, 1[argmax s_d == argmax s_D]) with both argmaxes detached and the target
  from the current model. Each row uses only its own role's loss.
- One pass, batch of 1 row, gradients accumulated over 8 rows (1,024 updates for 8,192 rows),
  AdamW lr 2e-5 (LoRA) / 2e-4 (heads), weight decay 0.01, clip 1.0, constant LR (the paper
  gives no schedule). Images 336x336 bicubic (set here via EARLY_EXIT_IMAGE_SIZE).

Answer-fit rows come from each source's answer_fit split and agreement-fit rows from its
confidence_fit split, so the two roles are image-disjoint. Domains whose data is not on this
machine can be dropped with --domains; the manifest records exactly which rows were used.
"""
from __future__ import annotations

import os

os.environ.setdefault("EARLY_EXIT_IMAGE_SIZE", "336")  # before batching is imported

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from early_exit_probe.batching import collate, extract_depth_concats
from early_exit_probe.data_aokvqa import AOKVQADataset, load_or_build_split_index
from peft import get_peft_model_state_dict, set_peft_model_state_dict

from early_exit_probe.model import MODELS, build_probe, load_backbone, load_processor, model_dims, resolve_model

REPO_ROOT = Path(__file__).resolve().parents[1]
SPLIT_INDEX_PATH = REPO_ROOT / "early_exit_probe" / "outputs" / "aokvqa_split_index.json"

# Paper Table 3: (answer-fit, agreement-fit) rows per training domain.
TABLE3 = {"A-OKVQA": (3363, 987), "CUB-200": (1256, 337), "ScienceQA": (1236, 332),
          "ImageNet": (303, 46), "iNaturalist": (242, 90)}
POOL_SEED = 26091615
# Component ablations (paper Sec. 6 TODO), each one change from the main recipe.
ABLATIONS = {
    "none": {"probe": "film_hidden"},
    "no_film": {"probe": "film_hidden", "film": False},
    "independent": {"probe": "independent"},
    "no_last": {"probe": "film_hidden", "last_context": False},
    "no_lora": {"probe": "film_hidden"},            # adapters stay at their B=0 init (frozen)
    "selected_depth": {"probe": "film_hidden", "depths": [8, 12, 20, 28]},
    # Same answer-fit rows in the same order as the main pool, agreement-fit rows dropped, so
    # there is no agreement loss and the agreement head stays at its random init (do not route
    # with it). 6,400 rows / 800 updates on the 5-domain pool instead of 8,192 / 1,024; each
    # answer row still contributes loss/accum exactly once, as in the main run.
    "no_agreement": {"probe": "film_hidden"},
}
ANSWER_ONLY = {"no_agreement"}
RESUME_FILE = "resume_state.pt"
NOT_COMPARED = {"output_dir", "crash_after_updates"}  # args a resumed run may change


def load_source(name: str, split: str):
    if name == "A-OKVQA":
        return AOKVQADataset("train", split, load_or_build_split_index(SPLIT_INDEX_PATH))
    if name == "ScienceQA":
        from early_exit_probe.data_scienceqa import ScienceQATrainDataset
        return ScienceQATrainDataset(split)
    from early_exit_probe.data_classification import SOURCES, ClassificationTrainDataset
    if name not in SOURCES:
        raise SystemExit(f"no loader for {name} on this machine; drop it with --domains")
    return ClassificationTrainDataset(name, split)


def build_pool(domains, seed):
    """Fixed ordered list of (domain, role, split, index), plus its SHA-256 identity."""
    rng = random.Random(seed)
    datasets, rows = {}, []
    for name in domains:
        for role, split, n in (("answer", "answer_fit", TABLE3[name][0]),
                               ("agreement", "confidence_fit", TABLE3[name][1])):
            ds = datasets[(name, split)] = load_source(name, split)
            assert len(ds) >= n, f"{name}/{split} has {len(ds)} rows, Table 3 needs {n}"
            rows += [(name, role, split, i) for i in sorted(rng.sample(range(len(ds)), n))]
    rng.shuffle(rows)
    digest = hashlib.sha256("\n".join(f"{d}|{r}|{s}|{i}" for d, r, s, i in rows).encode()).hexdigest()
    return rows, datasets, digest


def truncate(rows, n, mode="first"):
    """First n rows of the pool, or ('spread') n rows taken round-robin over (domain, role)
    groups, each group in pool order, returned in pool order. Smoke tests only."""
    if mode == "first":
        return rows[:n]
    groups = {}
    for r in rows:
        groups.setdefault((r[0], r[1]), []).append(r)
    picked, k = [], 0
    while len(picked) < min(n, len(rows)):
        for g in groups.values():
            if k < len(g) and len(picked) < n:
                picked.append(g[k])
        k += 1
    keep = set(picked)
    return [r for r in rows if r in keep]


def row_loss(backbone, probe, depths, processor, device, example, role):
    batch, pos, correct = collate([example], processor)
    x = extract_depth_concats(backbone, batch, pos, device, depths=depths)
    out = {d: probe(x[d], d) for d in depths}
    final = depths[-1]
    if role == "answer":
        target = correct.to(device)
        return torch.stack([F.cross_entropy(out[d][0], target) for d in depths]).mean()
    pred_final = out[final][0].argmax(dim=-1).detach()
    losses = []
    for d in depths[:-1]:
        logits, z = out[d]
        pred_d = logits.argmax(dim=-1).detach()
        a = probe.agreement_logits_for_predicted(z, pred_d)
        losses.append(F.binary_cross_entropy_with_logits(a, (pred_d == pred_final).float()))
    return torch.stack(losses).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="+", default=list(TABLE3))
    ap.add_argument("--pool_seed", type=int, default=POOL_SEED)
    ap.add_argument("--seed", type=int, default=POOL_SEED, help="init/torch seed (vary for repeat runs)")
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr_lora", type=float, default=2e-5)
    ap.add_argument("--lr_heads", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--max_rows", type=int, default=None, help="truncate the pool (smoke tests)")
    ap.add_argument("--max_rows_mode", default="first", choices=("first", "spread"),
                    help="with --max_rows: 'first' N rows of the pool, or 'spread' = round-robin over "
                         "(domain, role) groups so every domain and role appears (smoke tests)")
    ap.add_argument("--crash_after_updates", type=int, default=None,
                    help="TEST ONLY: exit with an error right after the resume state at this update is "
                         "saved, to check that a rerun resumes")
    ap.add_argument("--ablation", default="none", choices=list(ABLATIONS))
    ap.add_argument("--model", default="2b",
                    help=f"backbone: {' / '.join(MODELS)} or a full Hugging Face id (hidden size and layer "
                         "count are read from its config; the recipe is otherwise unchanged)")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--resume_every", type=int, default=32,
                    help="save a resume state (adapter, heads, optimizer, RNG) every N updates; a rerun with "
                         "the same arguments and output_dir continues from it instead of starting over")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda"

    model_id = resolve_model(args.model)
    hidden, n_layers = model_dims(model_id)
    rows, datasets, digest = build_pool(args.domains, args.pool_seed)
    if args.ablation in ANSWER_ONLY:
        rows = [r for r in rows if r[1] == "answer"]  # filtering keeps the main pool's order
    if args.max_rows:
        rows = truncate(rows, args.max_rows, args.max_rows_mode)
    counts = {f"{d}/{r}": sum(1 for x in rows if x[0] == d and x[1] == r) for d in args.domains for r in ("answer", "agreement")}
    used_digest = hashlib.sha256("\n".join(f"{d}|{r}|{s}|{i}" for d, r, s, i in rows).encode()).hexdigest()
    resume_path = out_dir / RESUME_FILE
    resume = torch.load(resume_path, map_location="cpu", weights_only=False) if resume_path.exists() else None
    if resume is not None:
        same = {k: v for k, v in vars(args).items() if k not in NOT_COMPARED}
        if resume["used_rows_sha256"] != used_digest or resume["args"] != same:
            raise SystemExit(f"{resume_path} was written by a run with different rows or arguments; "
                             "delete the output directory to start over")
        print(f"[train] resuming after update {resume['n_updates']} (row {resume['rows_done']})", flush=True)
    json.dump({"pool_sha256": digest, "pool_seed": args.pool_seed, "counts": counts,
               "used_rows_sha256": used_digest,
               "rows": [list(r) for r in rows], "args": vars(args),
               "model_id": model_id, "hidden": hidden, "n_layers": n_layers,
               "image_size": os.environ["EARLY_EXIT_IMAGE_SIZE"]}, open(out_dir / "pool_manifest.json", "w"))
    print(f"[train] pool {len(rows)} rows sha256={digest}\n{counts}", flush=True)

    print(f"[train] backbone {model_id}: hidden {hidden}, {n_layers} decoder layers", flush=True)
    processor = load_processor(model_id)
    backbone = load_backbone(lora=True, lora_r=64, lora_alpha=128, lora_dropout=0.05,
                             model_id=model_id).to(device).train()
    # Recorded in every checkpoint's probe_config.json so evaluation rebuilds the same probe
    # and loads the same backbone.
    probe_cfg = {**ABLATIONS[args.ablation], "model_id": model_id, "hidden": hidden, "max_depth": n_layers}
    probe, depths = build_probe(probe_cfg["probe"],
                                **{k: v for k, v in probe_cfg.items() if k not in ("probe", "model_id")})
    # The agreement target and the reported "full depth" are depths[-1]; it must be the last layer.
    assert depths[-1] == n_layers, f"final probed depth {depths[-1]} is not {model_id}'s last layer {n_layers}"
    probe = probe.to(device).train()
    if args.ablation == "no_lora":
        for p in backbone.parameters():
            p.requires_grad_(False)
    lora_params = [p for p in backbone.parameters() if p.requires_grad]
    groups = [{"params": list(probe.parameters()), "lr": args.lr_heads}]
    if lora_params:
        groups.insert(0, {"params": lora_params, "lr": args.lr_lora})
    optimizer = torch.optim.AdamW(groups,
                                  weight_decay=args.weight_decay)
    print(f"[train] trainable: LoRA {sum(p.numel() for p in lora_params):,}  "
          f"heads {sum(p.numel() for p in probe.parameters()):,}", flush=True)

    n_updates, rows_done, elapsed_before, resumed_at, peak_before = 0, 0, 0.0, [], 0.0
    if resume is not None:
        set_peft_model_state_dict(backbone, resume["lora"])
        probe.load_state_dict(resume["probe"])
        optimizer.load_state_dict(resume["optimizer"])
        torch.set_rng_state(resume["rng_cpu"])
        torch.cuda.set_rng_state_all(resume["rng_cuda"])
        random.setstate(resume["rng_py"])
        n_updates, rows_done = resume["n_updates"], resume["rows_done"]
        elapsed_before, resumed_at = resume["elapsed_s"], resume["resumed_at"] + [resume["n_updates"]]
        peak_before = resume.get("peak_mem_gb", 0.0)

    def save_resume():
        tmp = resume_path.with_suffix(".tmp")
        torch.save({"used_rows_sha256": used_digest, "args": {k: v for k, v in vars(args).items() if k not in NOT_COMPARED},
                    "n_updates": n_updates, "rows_done": i, "elapsed_s": elapsed_before + time.perf_counter() - started,
                    "resumed_at": resumed_at, "peak_mem_gb": max(peak_before, torch.cuda.max_memory_allocated() / 1e9),
                    "lora": get_peft_model_state_dict(backbone), "probe": probe.state_dict(),
                    "optimizer": optimizer.state_dict(), "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state_all(), "rng_py": random.getstate()}, tmp)
        os.replace(tmp, resume_path)  # atomic: a crash mid-write keeps the previous state

    torch.cuda.reset_peak_memory_stats()
    log = open(out_dir / "train_log.jsonl", "a" if resume is not None else "w")
    started, window = time.perf_counter(), {"answer": [], "agreement": []}
    optimizer.zero_grad(set_to_none=True)
    for i, (name, role, split, idx) in enumerate(rows, 1):
        if i <= rows_done:  # resume states are written at update boundaries
            continue
        assert not (args.ablation in ANSWER_ONLY and role == "agreement")
        loss = row_loss(backbone, probe, depths, processor, device, datasets[(name, split)][idx], role)
        (loss / args.accum).backward()
        window[role].append(loss.item())
        if i % args.accum == 0 or i == len(rows):
            torch.nn.utils.clip_grad_norm_(lora_params + list(probe.parameters()), args.clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            n_updates += 1
            if n_updates % 16 == 0 or n_updates == 1:
                rec = {"update": n_updates, "rows": i, "elapsed_s": elapsed_before + time.perf_counter() - started,
                   "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
                       **{f"{k}_loss": sum(v) / len(v) for k, v in window.items() if v}}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(f"[train] update {n_updates} rows {i}/{len(rows)} " +
                      " ".join(f"{k}={v:.4f}" for k, v in rec.items() if k.endswith("_loss")) +
                      f" ({rec['elapsed_s']:.0f}s, peak {rec['peak_mem_gb']:.1f} GB)", flush=True)
                window = {"answer": [], "agreement": []}
            if n_updates % 256 == 0 or i == len(rows):
                save(backbone, probe, out_dir / f"checkpoint-{n_updates}", probe_cfg)
            if i < len(rows) and (n_updates % args.resume_every == 0 or n_updates % 256 == 0):
                save_resume()
                if args.crash_after_updates == n_updates:
                    raise SystemExit(f"[train] TEST: simulated crash after update {n_updates}")
    total = elapsed_before + time.perf_counter() - started
    peak = max(peak_before, torch.cuda.max_memory_allocated() / 1e9)
    print(f"[train] done: {n_updates} updates in {total:.0f}s ({total / len(rows):.2f} s/row), "
          f"peak GPU memory {peak:.1f} GB", flush=True)
    # Written last: its presence means training finished. Names the final checkpoint explicitly.
    json.dump({"final_checkpoint": f"checkpoint-{n_updates}", "n_updates": n_updates, "rows": len(rows),
               "train_seconds": total, "seconds_per_row": total / len(rows), "peak_mem_gb": peak,
               "gpu_total_gb": torch.cuda.get_device_properties(0).total_memory / 1e9,
               "resumed_after_updates": resumed_at}, open(out_dir / "train_done.json", "w"), indent=2)
    resume_path.unlink(missing_ok=True)  # optimizer state is large and not needed once finished


def save(backbone, probe, ckpt, probe_cfg):
    ckpt.mkdir(parents=True, exist_ok=True)
    backbone.save_pretrained(str(ckpt / "lora_adapter"))
    torch.save(probe.state_dict(), ckpt / "probe.pt")
    json.dump(probe_cfg, open(ckpt / "probe_config.json", "w"))
    print(f"[train] saved {ckpt}", flush=True)


if __name__ == "__main__":
    main()
