"""Per-layer predictions on held-out TRAINING-DOMAIN rows, for calibrating exits without any
test-domain data (the deployment setting a reviewer asked about).

Rows come from each source's 'calibration' split: the 70/15/15 partition in data_aokvqa.py,
data_scienceqa.py and data_classification.py puts them outside 'answer_fit' and
'confidence_fit', the only splits the training pool samples from. (ScienceQA and the
classification sources split by image; A-OKVQA splits by question, which data_aokvqa.py
documents as a close approximation because A-OKVQA mostly has one question per image.)
Within a split, rows are picked by SHA-256 rank, so the selection is fixed and model-free.

Default sizes match the earlier paper's training-side calibration cohort
(1,156 A-OKVQA + 432 ScienceQA + 412 CUB-200 = 2,000 rows).

Output: <checkpoint>/train_calibration_rows.pt in the routing_diagnosis_rows.pt format
({source: {depth: {field: tensor}}}), plus .meta.json (weights, image size, picked row ids)
and .timing.json. A cached file made from other weights or another selection is refused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from early_exit_probe.diagnose_routing import collect_dataset
from early_exit_probe.inference import checkpoint_model_id, load_checkpoint, probe_for_checkpoint
from early_exit_probe.model import load_backbone, load_processor
from early_exit_probe.train_every_layer import load_source

DEFAULT_SOURCES = ("A-OKVQA:1156", "ScienceQA:432", "CUB-200:412")
PICK_PREFIX = "goldilocks_train_calibration"
SPLIT = "calibration"


class Picked:
    """The picked rows of a dataset, re-indexed 0..n-1 (collect_dataset indexes by position)."""

    def __init__(self, ds, idx):
        self.ds, self.idx = ds, idx

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        return self.ds[self.idx[i]]


def choice_counts(name, ds):
    if name == "A-OKVQA":
        return [len(c) for c in ds.ds["choices"]]
    return list(ds.choice_counts)


def pick(name, n_rows, n):
    if n > n_rows:
        raise SystemExit(f"{name}/{SPLIT} has {n_rows} rows; asked for {n}")
    ranked = sorted(range(n_rows), key=lambda i: hashlib.sha256(f"{PICK_PREFIX}|{name}|{i}".encode()).hexdigest())
    return sorted(ranked[:n])


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--sources", nargs="+", default=list(DEFAULT_SOURCES), help="SOURCE:N_ROWS ...")
    ap.add_argument("--rows_file", default="train_calibration_rows.pt")
    ap.add_argument("--batch_size", type=int, default=None)
    args = ap.parse_args()

    ckpt = Path(args.checkpoint)
    rows_path = ckpt / args.rows_file
    meta_path, timing_path = rows_path.with_suffix(".meta.json"), rows_path.with_suffix(".timing.json")
    wanted = {s.split(":")[0]: int(s.split(":")[1]) for s in args.sources}

    datasets, picked = {}, {}
    for name, n in wanted.items():
        ds = load_source(name, SPLIT)
        datasets[name] = ds
        picked[name] = pick(name, len(ds), n)
    meta = {"probe_sha256": file_sha(ckpt / "probe.pt"),
            "adapter_sha256": file_sha(ckpt / "lora_adapter" / "adapter_model.safetensors"),
            "image_size": os.environ.get("EARLY_EXIT_IMAGE_SIZE"), "split": SPLIT, "pick_prefix": PICK_PREFIX,
            "picked_indices": picked}
    if rows_path.exists():
        old = json.load(open(meta_path)) if meta_path.exists() else None
        if old != meta:
            raise SystemExit(f"{rows_path} was made from other weights or another row selection; "
                             f"delete it or pass a new --rows_file")
        rows = torch.load(rows_path, weights_only=True)
    else:
        rows = {}
        json.dump(meta, open(meta_path, "w"))
    todo = [n for n in wanted if n not in rows]
    if not todo:
        print(f"[train-cal] {rows_path} already has {list(rows)}")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = checkpoint_model_id(ckpt)
    print(f"[train-cal] backbone {model_id}; sources {wanted}", flush=True)
    processor = load_processor(model_id)
    processor.tokenizer.padding_side = "left"
    backbone = load_backbone(lora=True, model_id=model_id).to(device).eval()
    probe, depths = probe_for_checkpoint(ckpt)
    probe = probe.to(device)
    load_checkpoint(backbone, probe, ckpt)
    probe.eval()
    timing = json.load(open(timing_path)) if timing_path.exists() else {}
    for name in todo:
        idx = picked[name]
        counts = choice_counts(name, datasets[name])
        t0 = time.perf_counter()
        rows[name] = collect_dataset(f"train-cal:{name}", Picked(datasets[name], idx), [counts[i] for i in idx],
                                     backbone, probe, processor, device, args.batch_size, depths)
        torch.save(rows, rows_path)  # incremental
        timing[name] = {"seconds": time.perf_counter() - t0, "rows": len(idx)}
        json.dump(timing, open(timing_path, "w"), indent=2)
    print(f"[train-cal] wrote {rows_path}", flush=True)


if __name__ == "__main__":
    main()
