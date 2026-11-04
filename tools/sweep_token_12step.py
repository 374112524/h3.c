#!/usr/bin/env python3
"""12@16 base vs token reduction: does more denoising steps absorb merged tokens?"""
import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path("/Users/qitmac001806/h3.c")
H3 = ROOT / "h3"
MODEL = Path("/Users/qitmac001806/models/MiniMax-H3")
OUT = ROOT / "bench_mps"
PROMPT = ("A red fox walks through fresh snow in a pine forest, camera tracking alongside, "
          "fast paw movement, snow crunching. overall_soundscape: soft wind and snow crunch.")
VARIANTS = [
    ("base12", {}, ["--steps", "12", "--sampler", "ab2", "--shift", "16"]),
    ("token12", {}, ["--steps", "12", "--sampler", "ab2", "--shift", "16", "--token-reduction"]),
    ("token12_b8_24", {"H3_TOKEN_REDUCTION_BLOCKS": "8:24"},
     ["--steps", "12", "--sampler", "ab2", "--shift", "16", "--token-reduction"]),
]


def run(name, extra, flags):
    seg = OUT / f"{name}.mp4"
    log = OUT / f"{name}.log"
    cmd = [str(H3), "-d", str(MODEL), "-p", PROMPT,
           "--width", "864", "--height", "480", "--frames", "56", "--seed", "42",
           "--vae-bf16", "-o", str(seg), *flags]
    env = os.environ.copy()
    env["H3_PROFILE"] = "1"
    env.update(extra)
    print(f"[{name}] {flags} {extra}", flush=True)
    with open(log, "w") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    if p.returncode != 0 or not seg.exists():
        print(log.read_text(errors="replace")[-1200:], flush=True)
        raise SystemExit(f"{name} failed")
    text = log.read_text(errors="replace")
    d = re.search(r"GPU Euler denoise\s+wall=\s*([0-9.]+)s", text)
    v = re.search(r"video VAE decoder\s+total\s+wall=\s*([0-9.]+)s", text)
    return seg, float(d.group(1)) if d else None, float(v.group(1)) if v else None


def quality(ref, seg):
    def one(name):
        p = subprocess.run(["ffmpeg", "-v", "info", "-i", str(ref), "-i", str(seg),
                            "-lavfi", f"[0:v][1:v]{name}", "-f", "null", "-"],
                           capture_output=True, text=True)
        for line in p.stderr.splitlines():
            if name == "psnr" and "average:" in line:
                for t in line.split():
                    if t.startswith("average:"):
                        return float(t[8:])
            if name == "ssim" and "All:" in line:
                for t in line.split():
                    if t.startswith("All:"):
                        return float(t[4:])
        return None
    return one("psnr"), one("ssim")


def main():
    rows = []
    base = None
    for name, extra, flags in VARIANTS:
        seg, d, v = run(name, extra, flags)
        if name == "base12":
            base = seg
            psnr = ssim = None
        else:
            psnr, ssim = quality(base, seg)
        rows.append(dict(name=name, denoise=d, vae=v, psnr=psnr, ssim=ssim, seg=str(seg)))
        print(f"{name:14s} denoise={d} vae={v} psnr={psnr} ssim={ssim}", flush=True)
    (OUT / "twelve_results.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
