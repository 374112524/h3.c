#!/usr/bin/env python3
"""Interleaved MPSGraph SDPA A/B: head-major (default) vs row-major output."""
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path("/Users/qitmac001806/h3.c")
H3 = ROOT / "h3"
MODEL = Path("/Users/qitmac001806/models/MiniMax-H3")
TURBO = Path("/Users/qitmac001806/models/h3-loras/acceleration/minimax_turbo_v4/minimax_h3_turbo_v4_step600_ema.safetensors")
OUT = ROOT / "bench_mps"
PROMPT = ("A red fox walks through fresh snow in a pine forest, camera tracking alongside, "
          "fast paw movement, snow crunching. overall_soundscape: soft wind and snow crunch.")
RUNS = [("default", []), ("row", ["--use-slower-row-major-attention-output"]),
        ("default", []), ("row", ["--use-slower-row-major-attention-output"])]


def run(tag, i, flags):
    seg = OUT / f"ab_{tag}_{i}.mp4"
    log = OUT / f"ab_{tag}_{i}.log"
    cmd = [str(H3), "-d", str(MODEL), "-p", PROMPT,
           "--width", "864", "--height", "480", "--frames", "56",
           "--steps", "8", "--seed", "42", "--sampler", "euler",
           "--lora", str(TURBO), "--lora-steps", "8", "--lora-shift", "7",
           "--vae-bf16", "-o", str(seg), *flags]
    env = os.environ.copy()
    env["H3_PROFILE"] = "1"
    print(f"[{tag}{i}] {' '.join(flags)}", flush=True)
    with open(log, "w") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    if p.returncode != 0 or not seg.exists():
        print(log.read_text(errors="replace")[-1200:], flush=True)
        raise SystemExit(f"{tag}{i} failed")
    text = log.read_text(errors="replace")
    d = re.search(r"GPU Euler denoise\s+wall=\s*([0-9.]+)s", text)
    v = re.search(r"video VAE decoder\s+total\s+wall=\s*([0-9.]+)s", text)
    return seg, float(d.group(1)) if d else None, float(v.group(1)) if v else None


def main():
    rows = []
    for i, (tag, flags) in enumerate(RUNS, 1):
        seg, d, v = run(tag, i, flags)
        rows.append(dict(tag=tag, run=i, denoise=d, vae=v, seg=str(seg)))
        print(f"{tag}{i}: denoise={d} vae={v}", flush=True)
    def med(tag):
        xs = sorted(r["denoise"] for r in rows if r["tag"] == tag)
        return xs[len(xs)//2], min(xs)
    for tag in ("default", "row"):
        m, mn = med(tag)
        print(f"{tag}: median={m:.3f}s min={mn:.3f}s", flush=True)
    (OUT / "ab_mpsgraph.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
