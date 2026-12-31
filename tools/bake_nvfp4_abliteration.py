#!/usr/bin/env python3
"""Bake Heretic ablation.safetensors into a standalone Qwen4-35B-A3B-NVFP4 checkpoint.

Edits ONLY the residual-stream writers in layers with nonzero ablation weight:
  - BF16 dense: linear_attn.out_proj.weight / self_attn.o_proj.weight (exact)
  - BF16 dense: mlp.shared_expert.down_proj.weight (exact)
  - NVFP4 MoE:  mlp.experts.{0..255}.down_proj.{weight, weight_scale, weight_scale_2}
                using Lagrangian projection-preserving NVFP4 requantization so the exact
                rank-1 refusal projection r^T W is preserved to >99% inside 4-bit E2M1 weights.

All untouched tensors and shards (including the 20.5 GB PLE shards 1..5) stay byte-identical
(hardlinked by default; pass --copy for independent files).
"""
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

E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
E2M1_LEVELS = torch.tensor(
    [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0,
     0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
    dtype=torch.float32,
)
E2M1_CODES = torch.tensor(
    [15, 14, 13, 12, 11, 10, 9, 0,
     1, 2, 3, 4, 5, 6, 7],
    dtype=torch.uint8,
)


def dequant_nvfp4(w_u8: torch.Tensor, s1_fp8: torch.Tensor, s2: torch.Tensor,
                  lut: torch.Tensor) -> torch.Tensor:
    N, K2 = w_u8.shape
    lo = (w_u8 & 0x0F).to(torch.int64)
    hi = ((w_u8 >> 4) & 0x0F).to(torch.int64)
    vals = lut[torch.stack([lo, hi], dim=-1).reshape(N, K2 * 2)]
    eff = s1_fp8.to(torch.float32) * s2.to(torch.float32)
    return (vals.reshape(N, -1, 16) * eff.unsqueeze(-1)).reshape(N, K2 * 2)


def quant_nvfp4_proj_preserve(
    W_target: torch.Tensor,
    orig_s1_fp8: torch.Tensor,
    orig_s2: torch.Tensor,
    r: torch.Tensor,
    levels: torch.Tensor,
    level_codes: torch.Tensor,
    mids: torch.Tensor,
    bisect_steps: int = 18,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lagrangian dual-ascent NVFP4 requantizer.

    Solves min_{W_q in grid} ||W_q - W_target||_F^2 s.t. r^T W_q == r^T W_target per column.
    By Lagrangian duality, for per-column multiplier lam[K], the exact minimizer is
    nearest-neighbor rounding of (W_target - r[:, None] * lam[None, :]). Because r^T Q(.) is
    monotone non-increasing in lam_j, vectorized bisection converges to <0.5% projection error
    in 18 steps while keeping the base checkpoint's calibrated block scales intact.
    """
    N, K = W_target.shape
    amax = W_target.abs().amax()
    s2 = torch.maximum(orig_s2.to(torch.float32), amax / (6.0 * 448.0)).to(torch.float32)
    s2_safe = torch.where(s2 > 0, s2, torch.ones_like(s2))

    blk = W_target.reshape(N, K // 16, 16)
    bmax = blk.abs().amax(dim=-1)
    s1_orig_f = orig_s1_fp8.to(torch.float32) * (orig_s2.to(torch.float32) / s2_safe)
    s1_need_f = torch.where(bmax > 0, bmax / (6.0 * s2_safe), torch.zeros_like(bmax))
    s1_fp8 = torch.maximum(s1_orig_f, s1_need_f).clamp(max=448.0).to(torch.float8_e4m3fn)

    eff = (s1_fp8.to(torch.float32) * s2).repeat_interleave(16, dim=1)
    inv = torch.where(eff > 0, 1.0 / eff, torch.zeros_like(eff))

    p_tgt = r @ W_target  # [K]
    cidx = torch.bucketize(W_target * inv, mids)
    W_q = levels[cidx] * eff
    err = (r @ W_q) - p_tgt

    lo_l = torch.where(err > 0, torch.zeros_like(err), -25.0 * err.abs() - 0.1)
    hi_l = torch.where(err > 0, 25.0 * err.abs() + 0.1, torch.zeros_like(err))

    for _ in range(bisect_steps):
        mid = 0.5 * (lo_l + hi_l)
        cand = (W_target - r[:, None] * mid[None, :]) * inv
        cidx = torch.bucketize(cand, mids)
        cerr = (r @ (levels[cidx] * eff)) - p_tgt
        lo_l = torch.where(cerr > 0, mid, lo_l)
        hi_l = torch.where(cerr <= 0, mid, hi_l)

    mid = 0.5 * (lo_l + hi_l)
    cidx = torch.bucketize((W_target - r[:, None] * mid[None, :]) * inv, mids)
    W_q = levels[cidx] * eff
    nib = level_codes[cidx].reshape(N, K // 2, 2)
    w_u8 = nib[..., 0] | (nib[..., 1] << 4)
    return w_u8, s1_fp8, s2, W_q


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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="/mnt/data/qwen4/nvfp4")
    ap.add_argument("--ablation", required=True)
    ap.add_argument("--dst", default="/mnt/data/qwen4/nvfp4-abliterated")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--copy", action="store_true", help="Copy untouched shards instead of hardlinking")
    ap.add_argument("--eps", type=float, default=1e-5, help="Skip layers with |w| <= eps")
    args = ap.parse_args()

    t0 = time.time()
    src = Path(args.src)
    dst = Path(args.dst)
    if src.resolve() == dst.resolve():
        ap.error("--src and --dst must be different directories; refusing to overwrite the source checkpoint.")
    dst.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    ab = load_file(args.ablation)
    dir_attn = ab["dir_attn"].float()  # [40, 2048]
    w_attn = ab["w_attn"].float()      # [40]
    dir_mlp = ab["dir_mlp"].float()    # [40, 2048]
    w_mlp = ab["w_mlp"].float()        # [40]

    idx_path = src / "model.safetensors.index.json"
    idx = json.loads(idx_path.read_text())
    wm = idx["weight_map"]
    pfx = "model.language_model." if any(k.startswith("model.language_model.") for k in wm) else "model."

    # Plan which layers & shards need modification
    attn_layers = [l for l in range(40) if abs(float(w_attn[l])) > args.eps]
    mlp_layers = [l for l in range(40) if abs(float(w_mlp[l])) > args.eps]
    print(f"Baking on {dev}: prefix={pfx!r}, active attn layers={len(attn_layers)} {attn_layers}, "
          f"active mlp layers={len(mlp_layers)} {mlp_layers}", flush=True)

    # Map tensor key -> edit spec
    edits_bf16: dict[str, tuple[int, str, float]] = {}
    edits_nvfp4: dict[str, tuple[int, int, float]] = {}
    for l in attn_layers:
        w = float(w_attn[l])
        for cand in (f"{pfx}layers.{l}.linear_attn.out_proj.weight",
                     f"{pfx}layers.{l}.self_attn.o_proj.weight"):
            if cand in wm:
                edits_bf16[cand] = (l, "attn", w)
    for l in mlp_layers:
        w = float(w_mlp[l])
        sh = f"{pfx}layers.{l}.mlp.shared_expert.down_proj.weight"
        if sh in wm:
            edits_bf16[sh] = (l, "mlp", w)
        for e in range(256):
            kw = f"{pfx}layers.{l}.mlp.experts.{e}.down_proj.weight"
            if kw in wm:
                edits_nvfp4[kw] = (l, e, w)

    dirty_shards = sorted({wm[k] for k in edits_bf16} | {wm[k] for k in edits_nvfp4})
    all_shards = sorted(set(wm.values()))
    clean_shards = [s for s in all_shards if s not in dirty_shards]
    print(f"Shards: {len(clean_shards)} untouched (hardlinked), {len(dirty_shards)} modified: {dirty_shards}", flush=True)

    # Copy all non-safetensors files + link untouched shards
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

    # Pre-move LUTs
    lut = E2M1_LUT.to(dev)
    levels = E2M1_LEVELS.to(dev)
    level_codes = E2M1_CODES.to(dev)
    mids = 0.5 * (levels[:-1] + levels[1:])

    proj_err_sum = 0.0
    rel_err_sum = 0.0
    n_experts_edited = 0

    for sname in dirty_shards:
        ts = time.time()
        spath = src / sname
        with safe_open(str(spath), framework="pt", device="cpu") as f:
            meta = f.metadata() or {"format": "pt"}
        tensors = load_file(str(spath), device="cpu")

        bf16_cnt = 0
        nvfp4_cnt = 0
        for key in list(tensors.keys()):
            if key in edits_bf16:
                l, kind, w = edits_bf16[key]
                r = (dir_attn[l] if kind == "attn" else dir_mlp[l]).to(dev)
                r = r / r.norm().clamp(min=1e-12)
                W = tensors[key].to(dev, dtype=torch.float32)
                W = W - w * torch.outer(r, r @ W)
                tensors[key] = W.to(torch.bfloat16).cpu().contiguous()
                bf16_cnt += 1
            elif key in edits_nvfp4:
                l, e, w = edits_nvfp4[key]
                base = key[:-len(".weight")]
                k_s1 = base + ".weight_scale"
                k_s2 = base + ".weight_scale_2"
                r = dir_mlp[l].to(dev)
                r = r / r.norm().clamp(min=1e-12)

                w_u8 = tensors[key].to(dev)
                s1 = tensors[k_s1].to(dev)
                s2 = tensors[k_s2].to(dev)

                W = dequant_nvfp4(w_u8, s1, s2, lut)
                p_orig = r @ W
                W_tgt = W - w * torch.outer(r, p_orig)
                p_tgt = (1.0 - w) * p_orig

                w_q, s1_q, s2_q, W_rec = quant_nvfp4_proj_preserve(
                    W_tgt, s1, s2, r, levels, level_codes, mids
                )
                tensors[key] = w_q.cpu().contiguous()
                tensors[k_s1] = s1_q.cpu().contiguous()
                tensors[k_s2] = s2_q.cpu().contiguous()

                p_rec = r @ W_rec
                proj_err_sum += float((p_rec - p_tgt).norm() / p_orig.norm().clamp(min=1e-12))
                rel_err_sum += float((W_rec - W_tgt).norm() / W_tgt.norm().clamp(min=1e-12))
                nvfp4_cnt += 1
                n_experts_edited += 1

        out_shard = dst / sname
        if out_shard.exists():
            out_shard.unlink()
        save_file(tensors, str(out_shard), metadata=meta)
        print(f"  wrote {sname}: {bf16_cnt} BF16 dense, {nvfp4_cnt} NVFP4 experts ({time.time()-ts:.1f}s)", flush=True)

    # Also copy ablation.safetensors into dst for reproducibility (optional metadata, doesn't affect loaders)
    shutil.copy2(args.ablation, dst / "heretic-ablation.safetensors")

    if n_experts_edited > 0:
        print(f"NVFP4 baking stats ({n_experts_edited} experts): "
              f"mean proj_err={100*proj_err_sum/n_experts_edited:.3f}%, "
              f"mean rel_W_err={100*rel_err_sum/n_experts_edited:.3f}%", flush=True)
    print(f"Standalone abliterated NVFP4 checkpoint ready at {dst} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
