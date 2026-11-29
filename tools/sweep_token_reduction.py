#!/usr/bin/env python3
"""Sweep token-reduction schedules.

Shape: 864x480 output, 56 frames, turbo8 8@7, Euler, VAE BF16, seed 42, T2AV.
Base is bench_mps/ab_default_3.mp4 (no token reduction, native canvas).
Quality is PSNR/SSIM against the base video at 864x480.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/qitmac001806/h3.c")
H3 = ROOT / "h3"
MODEL = Path("/Users/qitmac001806/models/MiniMax-H3")
TURBO = Path("/Users/qitmac001806/models/h3-loras/acceleration/minimax_turbo_v4/minimax_h3_turbo_v4_step600_ema.safetensors")
OUT = ROOT / "bench_mps"
BASE = OUT / "ab_default_3.mp4"
PROMPT = ("A red fox walks through fresh snow in a pine forest, camera tracking alongside, "
          "fast paw movement, snow crunching. overall_soundscape: soft wind and snow crunch.")

VARIANTS = [
    ("tr_default", {}, ["--token-reduction"]),
    ("tr_early0", {"H3_TOKEN_REDUCTION_EARLY": "0"}, ["--token-reduction"]),
    ("tr_early2", {"H3_TOKEN_REDUCTION_EARLY": "2:40"}, ["--token-reduction"]),
    ("tr_early4", {"H3_TOKEN_REDUCTION_EARLY": "4:40"}, ["--token-reduction"]),
    ("tr_b8_24_e0", {"H3_TOKEN_REDUCTION_BLOCKS": "8:24", "H3_TOKEN_REDUCTION_EARLY": "0"}, ["--token-reduction"]),
    ("tr_b8_24_e2", {"H3_TOKEN_REDUCTION_BLOCKS": "8:24", "H3_TOKEN_REDUCTION_EARLY": "2:40"}, ["--token-reduction"]),
    ("tr_scale05", {"H3_TOKEN_REDUCTION_SCALE": "0.5"}, ["--token-reduction"]),
]


def run(name, env_extra, flags):
    seg = OUT / f"{name}.mp4"
    log = OUT / f"{name}.log"
    if seg.exists() and seg.stat().st_size > 0:
        print(f"[{name}] exists, skip", flush=True)
        return seg, log
    cmd = [str(H3), "-d", str(MODEL), "-p", PROMPT,
           "--width", "864", "--height", "480", "--frames", "56",
           "--steps", "8", "--seed", "42", "--sampler", "euler",
           "--lora", str(TURBO), "--lora-steps", "8", "--lora-shift", "7",
           "--vae-bf16", "-o", str(seg), *flags]
    env = os.environ.copy()
    env["H3_PROFILE"] = "1"
    env.update(env_extra)
    print(f"[{name}] {' '.join(f'{k}={v}' for k, v in env_extra.items())} {' '.join(flags)}", flush=True)
    with open(log, "w") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    if p.returncode != 0 or not seg.exists():
        print((log.read_text(errors="replace"))[-1200:], flush=True)
        raise SystemExit(f"{name} failed")
    return seg, log


def parse_log(log):
    text = log.read_text(errors="replace")
    d = re.search(r"GPU Euler denoise\s+wall=\s*([0-9.]+)s", text)
    v = re.search(r"video VAE decoder\s+total\s+wall=\s*([0-9.]+)s", text)
    p = re.findall(r"peak=\s*([0-9.]+)GiB", text)
    return (float(d.group(1)) if d else None,
            float(v.group(1)) if v else None,
            max(map(float, p)) if p else None)


def quality(ref, seg):
    def get(args):
        p = subprocess.run(["ffmpeg", "-v", "info", "-i", str(ref), "-i", str(seg),
                            "-lavfi", args, "-f", "null", "-"], capture_output=True, text=True)
        for line in p.stderr.splitlines():
            if args.startswith("psnr") and "average:" in line:
                for tok in line.split():
                    if tok.startswith("average:"):
                        return float(tok[8:])
            if args.startswith("ssim") and "All:" in line:
                for tok in line.split():
                    if tok.startswith("All:"):
                        return float(tok[4:])
        return None
    return get("psnr"), get("ssim")


def main():
    if not BASE.exists():
        run("default", {}, [])
    base_seg = BASE
    rows = []
    for name, env_extra, flags in VARIANTS:
        seg, log = run(name, env_extra, flags)
        d, v, peak = parse_log(log)
        psnr, ssim = quality(base_seg, seg)
        rows.append(dict(name=name, denoise=d, vae=v, peak=peak, psnr=psnr, ssim=ssim, seg=str(seg)))
        print(f"{name:14s} denoise={d} vae={v} peak={peak} psnr={psnr} ssim={ssim}", flush=True)
    (OUT / "token_results.json").write_text(json.dumps(rows, indent=2))
    print("wrote", OUT / "token_results.json")


if __name__ == "__main__":
    main()
