#!/usr/bin/env python3
"""Bake Heretic ablation.safetensors into BF16 Qwen/Qwen4-35B-A3B for exact GGUF conversion."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def link_or_copy(src: Path, dst: Path, copy: bool):
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        shutil.copy2(src, dst)
    else:
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="/mnt/data/qwen4/bf16")
    ap.add_argument("--ablation", required=True)
    ap.add_argument("--dst", default="/mnt/data/qwen4/bf16-abliterated")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--copy", action="store_true")
    ap.add_argument("--eps", type=float, default=1e-5)
    args = ap.parse_args()

    t0 = time.time()
    src = Path(args.src)
    dst = Path(args.dst)
    if src.resolve() == dst.resolve():
        ap.error("--src and --dst must be different directories; refusing to overwrite the source checkpoint.")
    dst.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    ab = load_file(args.ablation)
    dir_attn = ab["dir_attn"].float()
    w_attn = ab["w_attn"].float()
    dir_mlp = ab["dir_mlp"].float()
    w_mlp = ab["w_mlp"].float()

    idx = json.loads((src / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    pfx = "model.language_model." if any(k.startswith("model.language_model.") for k in wm) else "model."

    edits: dict[str, tuple[int, str, float]] = {}
    for l in range(40):
        wa = float(w_attn[l])
        if abs(wa) > args.eps:
            for cand in (f"{pfx}layers.{l}.linear_attn.out_proj.weight",
                         f"{pfx}layers.{l}.self_attn.o_proj.weight"):
                if cand in wm:
                    edits[cand] = (l, "attn", wa)
        wm_l = float(w_mlp[l])
        if abs(wm_l) > args.eps:
            for cand in (f"{pfx}layers.{l}.mlp.shared_expert.down_proj.weight",
                         f"{pfx}layers.{l}.mlp.experts.down_proj"):
                if cand in wm:
                    edits[cand] = (l, "mlp", wm_l)

    dirty_shards = sorted({wm[k] for k in edits})
    all_shards = sorted(set(wm.values()))
    clean_shards = [s for s in all_shards if s not in dirty_shards]
    print(f"BF16 baking on {dev}: {len(edits)} tensors across {len(dirty_shards)}/{len(all_shards)} shards", flush=True)

    for p in sorted(src.iterdir()):
        if p.name.endswith(".safetensors") or p.name in (".cache", ".qwengine-download.lock"):
            continue
        out_p = dst / p.name
        if p.is_dir():
            if out_p.exists():
                shutil.rmtree(out_p)
            shutil.copytree(p, out_p)
        else:
            shutil.copy2(p, out_p)

    for sname in clean_shards:
        link_or_copy(src / sname, dst / sname, args.copy)

    for sname in dirty_shards:
        ts = time.time()
        spath = src / sname
        with safe_open(str(spath), framework="pt", device="cpu") as f:
            meta = f.metadata() or {"format": "pt"}
        tensors = load_file(str(spath), device="cpu")
        cnt = 0
        for key in list(tensors.keys()):
            if key not in edits:
                continue
            l, kind, w = edits[key]
            r = (dir_attn[l] if kind == "attn" else dir_mlp[l]).to(dev)
            r = r / r.norm().clamp(min=1e-12)
            W = tensors[key].to(dev, dtype=torch.float32)
            if W.ndim == 2:
                # [H, K]
                W = W - w * torch.outer(r, r @ W)
            elif W.ndim == 3:
                # [E, H, K]
                proj = torch.einsum("h,ehk->ek", r, W)
                W = W - w * torch.einsum("h,ek->ehk", r, proj)
            else:
                raise ValueError(f"unexpected ndim for {key}: {W.shape}")
            tensors[key] = W.to(torch.bfloat16).cpu().contiguous()
            cnt += 1
        out_shard = dst / sname
        if out_shard.exists():
            out_shard.unlink()
        save_file(tensors, str(out_shard), metadata=meta)
        print(f"  wrote {sname}: {cnt} BF16 tensors ({time.time()-ts:.1f}s)", flush=True)

    print(f"BF16 abliterated checkpoint ready at {dst} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
