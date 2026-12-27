"""Helpers for rerun_all.sh: preflight checks, per-run provenance, and upload of each run's
outputs to a PRIVATE Hugging Face repo with file-by-file verification.

Tokens are read only from the environment (HF_TOKEN) and are never printed, logged or
written anywhere. Before anything is uploaded, every file is scanned for the token's bytes and
the upload is refused if it appears.

  python -m early_exit_probe.rerun_tools preflight --repo USER/NAME [--need_8b]
  python -m early_exit_probe.rerun_tools run_info --run_dir DIR --settings k=v ...
  python -m early_exit_probe.rerun_tools upload --repo USER/NAME --run_dir DIR --path_in_repo P
  python -m early_exit_probe.rerun_tools verify --repo USER/NAME --run_dir DIR --path_in_repo P
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MMEB_IMAGE_ROOT = REPO_ROOT / "data_eval" / "mmeb_images"
# MMEB-eval image folders diagnose_routing reads (A-OKVQA eval comes from HuggingFaceM4/A-OKVQA).
MMEB_IMAGE_DIRS = ("N24News", "HatefulMemes", "VOC2007", "ImageNet-A", "ImageNet-R", "ObjectNet",
                   "Country211", "Visual7W", "ScienceQA")
# Never uploaded: resumable training state (large, holds optimizer moments) and temp files.
EXCLUDE_NAMES = {"resume_state.pt", "resume_state.tmp"}
PACKAGES = ("torch", "transformers", "peft", "accelerate", "huggingface_hub", "datasets", "safetensors",
            "pyarrow", "pillow", "numpy")


def fail(msg):
    raise SystemExit(f"[rerun] ERROR: {msg}")


def token():
    t = os.environ.get("HF_TOKEN", "").strip()
    if not t:
        fail("HF_TOKEN is not set (export it, or put it in the file named by ENV_FILE)")
    return t


def api():
    from huggingface_hub import HfApi
    return HfApi(token=token())


# ---------------------------------------------------------------- preflight

def ensure_private_repo(repo):
    from huggingface_hub.utils import RepositoryNotFoundError
    a = api()
    try:
        info = a.repo_info(repo, repo_type="model")
    except RepositoryNotFoundError:
        a.create_repo(repo, repo_type="model", private=True)
        info = a.repo_info(repo, repo_type="model")
        print(f"[rerun] created private repo {repo}")
    if not info.private:
        fail(f"{repo} exists and is PUBLIC; refusing to upload. Make it private on the Hub or pick another --repo")
    print(f"[rerun] repo {repo} exists and is private")


def versions():
    out = {}
    for p in PACKAGES:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


def check_versions():
    vers = versions()
    missing = [p for p, v in vers.items() if v is None]
    if missing:
        fail(f"missing packages {missing}; pip install -r early_exit_probe/requirements_rerun.txt")
    major_minor = tuple(int(x) for x in vers["transformers"].split(".")[:2])
    if major_minor < (4, 57):
        fail(f"transformers {vers['transformers']} has no Qwen3-VL; need >= 4.57 (requirements_rerun.txt)")
    print("[rerun] versions " + " ".join(f"{k}={v}" for k, v in vers.items()))


def check_gpu(need_8b):
    import torch
    if not torch.cuda.is_available():
        fail("no CUDA GPU visible to torch")
    p = torch.cuda.get_device_properties(0)
    gb = p.total_memory / 1e9
    print(f"[rerun] GPU {p.name}, {gb:.0f} GB, torch {torch.__version__} (CUDA {torch.version.cuda})")
    if need_8b and gb < 40:
        print(f"[rerun] WARNING: {gb:.0f} GB is likely too small for 8B training; the smoke test will tell")


def check_gated_imagenet():
    from huggingface_hub import auth_check
    try:
        auth_check("ILSVRC/imagenet-1k", repo_type="dataset", token=token())
    except Exception as e:  # GatedRepoError / RepositoryNotFoundError, never includes the token
        fail(f"no access to the gated ILSVRC/imagenet-1k dataset ({type(e).__name__}); accept its terms "
             "on the Hub with the account that owns HF_TOKEN")
    print("[rerun] ImageNet (gated) access ok")


def ensure_mmeb_images():
    done = MMEB_IMAGE_ROOT / ".complete"  # written only after a full extraction
    dirs = [MMEB_IMAGE_ROOT / d for d in MMEB_IMAGE_DIRS]
    if done.exists() and all(d.is_dir() and any(d.iterdir()) for d in dirs):
        print(f"[rerun] eval images present in {MMEB_IMAGE_ROOT}")
        return
    from huggingface_hub import hf_hub_download
    tmp = REPO_ROOT / "data_eval" / "_download"
    print("[rerun] downloading TIGER-Lab/MMEB-eval images.zip (7.1 GB) ...", flush=True)
    zpath = hf_hub_download("TIGER-Lab/MMEB-eval", "images.zip", repo_type="dataset", local_dir=tmp)
    MMEB_IMAGE_ROOT.mkdir(parents=True, exist_ok=True)
    counts = dict.fromkeys(MMEB_IMAGE_DIRS, 0)
    with zipfile.ZipFile(zpath) as z:
        for m in z.infolist():
            top = m.filename.split("/")[0]
            if top in counts and not m.is_dir() and "/._" not in m.filename and ".." not in m.filename:
                z.extract(m, MMEB_IMAGE_ROOT)
                counts[top] += 1
    empty = [d for d, n in counts.items() if n == 0]
    if empty:
        fail(f"images.zip had no files for {empty}")
    shutil.rmtree(tmp, ignore_errors=True)
    done.write_text(json.dumps(counts, indent=2))
    print(f"[rerun] extracted eval images: {counts}")


def preflight(args):
    check_versions()
    check_gpu(args.need_8b)
    free = shutil.disk_usage(REPO_ROOT).free / 1e9
    need = 60 if args.need_8b else 35
    print(f"[rerun] free disk {free:.0f} GB")
    if free < need:
        print(f"[rerun] WARNING: under {need} GB free; models, data, images and checkpoints may not fit")
    a = api()
    who = a.whoami()
    print(f"[rerun] Hugging Face login ok (user {who.get('name')})")
    ensure_private_repo(args.repo)
    check_gated_imagenet()
    ensure_mmeb_images()
    print("[rerun] preflight ok")


# ---------------------------------------------------------------- provenance

def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, cwd=REPO_ROOT, timeout=60).stdout.strip()
    except Exception:
        return None


def run_info(args):
    run_dir = Path(args.run_dir)
    settings = dict(s.split("=", 1) for s in args.settings)
    import torch
    info = {
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": sh(["git", "rev-parse", "HEAD"]),
        "git_branch": sh(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "git_dirty_files": (sh(["git", "status", "--porcelain", "--untracked-files=no"]) or "").splitlines(),
        "settings": settings,  # only the named run settings; the environment is never dumped
        "image_size": os.environ.get("EARLY_EXIT_IMAGE_SIZE"),
        "python": sys.version,
        "platform": platform.platform(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda": torch.version.cuda,
        "versions": versions(),
        "pip_freeze": (sh([sys.executable, "-m", "pip", "freeze"]) or "").splitlines(),
    }
    for name in ("train_done.json", "pool_manifest.json"):
        f = run_dir / name
        if f.exists():
            d = json.load(open(f))
            info[name] = {k: v for k, v in d.items() if k != "rows"}  # the row list stays in its own file
    out = run_dir / (args.out or "run_info.json")
    json.dump(info, open(out, "w"), indent=2)
    print(f"[rerun] wrote {out}")


# ---------------------------------------------------------------- upload + verify

def local_files(run_dir):
    out = []
    for p in sorted(Path(run_dir).rglob("*")):
        if p.is_file() and p.name not in EXCLUDE_NAMES:
            out.append(p)
    return out


def contains(path, needle, chunk=1 << 24):
    with open(path, "rb") as f:
        prev = b""
        while True:
            buf = f.read(chunk)
            if not buf:
                return False
            if needle in prev + buf:
                return True
            prev = buf[-(len(needle) - 1):]


def secret_scan(files):
    needle = token().encode()
    bad = [str(p) for p in files if contains(p, needle)]
    if bad:
        fail(f"HF_TOKEN found inside {bad}; nothing uploaded. Remove it from those files first")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def git_blob_sha1(path):
    h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def verify(args):
    from huggingface_hub.hf_api import RepoFile
    a = api()
    if not a.repo_info(args.repo, repo_type="model").private:
        fail(f"{args.repo} is not private")
    run_dir, prefix = Path(args.run_dir), args.path_in_repo.strip("/")
    remote = {f.path: f for f in a.list_repo_tree(args.repo, path_in_repo=prefix, recursive=True, expand=True)
              if isinstance(f, RepoFile)}
    problems = []
    files = local_files(run_dir)
    for p in files:
        key = f"{prefix}/{p.relative_to(run_dir).as_posix()}"
        r = remote.get(key)
        if r is None:
            problems.append(f"missing on Hub: {key}")
        elif r.size != p.stat().st_size:
            problems.append(f"size differs: {key}")
        elif r.lfs is not None:
            if r.lfs.sha256 != sha256(p):
                problems.append(f"sha256 differs: {key}")
        elif r.blob_id != git_blob_sha1(p):
            # No sha256 reported (e.g. some Xet-stored files): download this file and hash it.
            from huggingface_hub import hf_hub_download
            import tempfile
            with tempfile.TemporaryDirectory() as tmp:
                got = hf_hub_download(args.repo, key, repo_type="model", local_dir=tmp, token=token())
                if sha256(Path(got)) != sha256(p):
                    problems.append(f"content differs: {key}")
    if problems:
        fail("upload verification failed:\n  " + "\n  ".join(problems[:50]))
    total = sum(p.stat().st_size for p in files) / 1e9
    print(f"[rerun] verified {len(files)} files ({total:.2f} GB) in {args.repo}/{prefix}: sizes and hashes match")


def upload(args):
    run_dir = Path(args.run_dir)
    files = local_files(run_dir)
    if not files:
        fail(f"nothing to upload in {run_dir}")
    secret_scan(files)
    ensure_private_repo(args.repo)
    a = api()
    print(f"[rerun] uploading {len(files)} files from {run_dir} to {args.repo}/{args.path_in_repo} ...", flush=True)
    a.upload_folder(repo_id=args.repo, repo_type="model", folder_path=str(run_dir),
                    path_in_repo=args.path_in_repo.strip("/"), ignore_patterns=sorted(EXCLUDE_NAMES),
                    commit_message=f"Add {args.path_in_repo}")
    verify(args)


def fetch(args):
    """Download a finished run folder from the Hub (e.g. onto a new GPU machine) and verify every file."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.hf_api import RepoFile
    run_dir, prefix = Path(args.run_dir), args.path_in_repo.strip("/")
    a = api()
    if not a.repo_info(args.repo, repo_type="model").private:
        fail(f"{args.repo} is not private")
    remote = [f.path for f in a.list_repo_tree(args.repo, path_in_repo=prefix, recursive=True) if isinstance(f, RepoFile)]
    if not remote:
        fail(f"nothing at {args.repo}/{prefix}")
    tmp = run_dir.parent / f".fetch_{run_dir.name}"
    print(f"[rerun] downloading {len(remote)} files from {args.repo}/{prefix} ...", flush=True)
    snapshot_download(args.repo, repo_type="model", local_dir=tmp, token=token(), allow_patterns=[f"{prefix}/*"])
    src = tmp / prefix
    run_dir.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.rglob("*")):
        if f.is_file():
            dst = run_dir / f.relative_to(src)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(f), str(dst))
    shutil.rmtree(tmp, ignore_errors=True)
    have = {f"{prefix}/{p.relative_to(run_dir).as_posix()}" for p in local_files(run_dir)}
    missing = [r for r in remote if r not in have and Path(r).name not in EXCLUDE_NAMES]
    if missing:
        fail(f"fetched folder is missing {len(missing)} files, e.g. {missing[:5]}")
    verify(args)  # local files against the Hub: sizes and hashes


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preflight")
    p.add_argument("--repo", required=True)
    p.add_argument("--need_8b", action="store_true")
    p = sub.add_parser("run_info")
    p.add_argument("--run_dir", required=True)
    p.add_argument("--settings", nargs="*", default=[])
    p.add_argument("--out", default=None, help="file name inside run_dir (default run_info.json)")
    for name in ("upload", "verify", "fetch"):
        p = sub.add_parser(name)
        p.add_argument("--repo", required=True)
        p.add_argument("--run_dir", required=True)
        p.add_argument("--path_in_repo", required=True)
    args = ap.parse_args()
    {"preflight": preflight, "run_info": run_info, "upload": upload, "verify": verify, "fetch": fetch}[args.cmd](args)


if __name__ == "__main__":
    main()
