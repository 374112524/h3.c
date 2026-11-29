#!/usr/bin/env python3
"""Sweep the implemented DiT knobs at one shape and report time/quality.

Shape: 864x480, 56 frames, turbo8 8@7, Euler, VAE BF16, seed 42, T2AV.
Variants only change one knob; `base` is the default.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/Users/qitmac001806/h3.c")
H3 = ROOT / "h3"
MODEL = Path("/Users/qitmac001806/models/MiniMax-H3")
TURBO = Path("/Users/qitmac001806/models/h3-loras/acceleration/minimax_turbo_v4/minimax_h3_turbo_v4_step600_ema.safetensors")
OUT = ROOT / "val_opt"
PROMPT = ("A red fox walks through fresh snow in a pine forest, camera tracking alongside, "
          "fast paw movement, snow crunching. overall_soundscape: soft wind and snow crunch.")

VARIANTS = [
    ("base", {}, []),
    ("cmd4", {"H3_DIT_COMMAND_BLOCKS": "4"}, []),
    ("cmd12", {"H3_DIT_COMMAND_BLOCKS": "12"}, []),
    ("cmd16", {"H3_DIT_COMMAND_BLOCKS": "16"}, []),
    ("per_block", {"H3_DIT_CONTINUE_EVERY_BLOCK": "1"}, []),
    ("mps_reuse0", {"H3_REUSE_MPS_COMMAND": "0"}, []),
    ("mps_reuse1", {"H3_REUSE_MPS_COMMAND": "1"}, []),
    ("int8_row_fc2", {}, ["--use-int8-row-fc2"]),
    ("token_reduction", {}, ["--token-reduction"]),
]


def run(name, env_extra, flags):
    seg = OUT / f"{name}.mp4"
    log = OUT / f"{name}.log"
    if seg.exists() and seg.stat().st_size > 0:
        print(f"[{name}] exists, skip", flush=True)
        return seg, log
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = [str(H3), "-d", str(MODEL), "-p", PROMPT,
           "--width", "864", "--height", "480", "--frames", "56",
           "--steps", "8", "--seed", "42", "--sampler", "euler",
           "--lora", str(TURBO), "--lora-steps", "8", "--lora-shift", "7",
           "--vae-bf16", "-o", str(seg), *flags]
    env = os.environ.copy()
    env["H3_PROFILE"] = "1"
    env.update(env_extra)
    print(f"[{name}] {' '.join(f'{k}={v}' for k, v in env_extra.items())} {' '.join(flags)}", flush=True)
    t0 = time.time()
    with open(log, "w") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    if p.returncode != 0 or not seg.exists():
        print((log.read_text(errors="replace"))[-1000:], flush=True)
        raise SystemExit(f"{name} failed")
    print(f"[{name}] {time.time()-t0:.1f}s", flush=True)
    return seg, log


def parse_log(log):
    text = log.read_text(errors="replace")
    import re
    denoise = vae = peak = None
    m = re.search(r"GPU Euler denoise\s+wall=\s*([0-9.]+)s", text)
    if m:
        denoise = float(m.group(1))
    m = re.search(r"video VAE decoder\s+total\s+wall=\s*([0-9.]+)s", text)
    if m:
        vae = float(m.group(1))
    peaks = re.findall(r"peak=\s*([0-9.]+)GiB", text)
    if peaks:
        peak = max(float(p) for p in peaks)
    return denoise, vae, peak


def frame_hash(seg):
    h = hashlib.sha256()
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(seg), "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    while True:
        chunk = p.stdout.read(1 << 20)
        if not chunk:
            break
        h.update(chunk)
    p.wait()
    return h.hexdigest()


def quality(ref, seg):
    p = subprocess.run(["ffmpeg", "-v", "info", "-i", str(ref), "-i", str(seg),
                        "-lavfi", "[0:v][1:v]psnr", "-f", "null", "-"],
                       capture_output=True, text=True)
    psnr = None
    for line in p.stderr.splitlines():
        if "PSNR" in line and "average:" in line:
            for tok in line.split():
                if tok.startswith("average:"):
                    psnr = float(tok[8:])
    p = subprocess.run(["ffmpeg", "-v", "info", "-i", str(ref), "-i", str(seg),
                        "-lavfi", "[0:v][1:v]ssim", "-f", "null", "-"],
                       capture_output=True, text=True)
    ssim = None
    for line in p.stderr.splitlines():
        if "SSIM" in line and "All:" in line:
            for tok in line.split():
                if tok.startswith("All:"):
                    ssim = float(tok[4:])
    return psnr, ssim


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base_seg = None
    rows = []
    for name, env_extra, flags in VARIANTS:
        seg, log = run(name, env_extra, flags)
        denoise, vae, peak = parse_log(log)
        if name == "base":
            base_seg = seg
        same = None
        psnr = ssim = None
        if base_seg is not None and seg != base_seg:
            same = frame_hash(seg) == frame_hash(base_seg)
            if not same:
                psnr, ssim = quality(base_seg, seg)
        rows.append(dict(name=name, denoise=denoise, vae=vae, peak=peak,
                         identical=same, psnr=psnr, ssim=ssim, seg=str(seg)))
        print(f"{name:16s} denoise={denoise} vae={vae} peak={peak} identical={same} psnr={psnr} ssim={ssim}", flush=True)
    (OUT / "results.json").write_text(json.dumps(rows, indent=2))
    print("wrote", OUT / "results.json")


if __name__ == "__main__":
    main()
