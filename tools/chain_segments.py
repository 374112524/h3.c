#!/usr/bin/env python3
"""Six 5 s segments -> one 30 s film, for h3.c.

- 3-step: TaoMate 3-step LoRA (+ optional per-segment style LoRA)
- 8-step: turbo v4 8@7    (+ optional per-segment style LoRA)
- Segment 1 is text-only; segment N>1 uses the previous segment's last
  frame as `--first-frame` (FL2VA). Segments are 124 frames = 5.1667 s;
  stitching xfades 0.2 s, so 6 segments -> exactly 30.0 s.

Edit PROMPTS or pass --prompts prompts.json (array of 6 strings). Styles:
`--style camera:0.8` applies one style to every segment, or `--styles
camera:0.8,none,realism:0.6,...` one entry per segment.

The script pre-merges base+style LoRAs with lora_tools.py (per-segment
scale baked in) and resumes existing segments.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/qitmac001806/h3.c")
H3 = ROOT / "h3"
MODEL = Path("/Users/qitmac001806/models/MiniMax-H3")
LORA_TOOLS = ROOT / "tools" / "lora_tools.py"
OUT = ROOT / "val_chain"

TaoMate = Path("/Users/qitmac001806/models/TaoMate-H3/adapter_model.safetensors")
Turbo = Path("/Users/qitmac001806/models/h3-loras/acceleration/minimax_turbo_v4/minimax_h3_turbo_v4_step600_ema.safetensors")
STYLES = {
    "camera": Path("/Users/qitmac001806/models/h3-loras/style/camera_motion/camera_motion_h3_lora_v1_3000_pruned.safetensors"),
    "realism": Path("/Users/qitmac001806/models/h3-loras/style/h3-realism-people-t2v-i2v-r2v.safetensors"),
    "motion": Path("/Users/qitmac001806/models/h3-loras/style/better_motion_h3_lora_v1_500.safetensors"),
    "anime": Path("/Users/qitmac001806/models/h3-loras/style/looping_sketch_anime/minimax_h3_looping_sketch_anime_v1.safetensors"),
}

PROMPTS = [
    "A red fox walks through fresh snow in a pine forest, camera tracking alongside, soft wind. overall_soundscape: soft wind and snow crunch.",
    "The same red fox continues through deeper snow, sniffing the air, camera follows. overall_soundscape: wind and snow crunch.",
    "The red fox trots faster, ears up, snow kicking up, camera tracks. overall_soundscape: wind and paws.",
    "The red fox breaks into a run through the trees, camera tracking, branches blur. overall_soundscape: wind and rapid pawsteps.",
    "The red fox slows to a walk, panting, snow on its fur, camera comes closer. overall_soundscape: breathing and wind.",
    "The red fox sits in the snow, looking around, camera slowly pulls back. overall_soundscape: soft wind.",
]

MODES = {
    "3step": dict(base=TaoMate, steps=3, shift_env="12", extra=["--lora-steps", "3"], style="camera:0.8"),
    "8step": dict(base=Turbo, steps=8, shift_env=None, extra=["--lora-steps", "8", "--lora-shift", "7"], style="realism:0.6"),
}


def run(cmd, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    return p.returncode


def merged_lora(mode, spec, segments_style):
    """spec is unused; segments_style is a list of (name, scale) or None."""
    key = json.dumps([mode, [(n, s) for n, s in segments_style]], sort_keys=True).encode()
    digest = hashlib.sha256(key).hexdigest()[:10]
    out = OUT / "merged" / f"{mode}_{digest}.safetensors"
    if out.exists():
        return out
    base = MODES[mode]["base"]
    args = [str(base) + ":1.0"]
    for name, scale in segments_style:
        args.append(f"{STYLES[name]}:{scale}")
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"[merge] {mode} {'+'.join(f'{n}:{s}' for n, s in segments_style)} -> {out}", flush=True)
    p = subprocess.run([sys.executable, str(LORA_TOOLS), str(out), *args])
    if p.returncode != 0 or not out.exists():
        raise SystemExit("LoRA merge failed")
    return out


def last_frame(seg, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(seg),
        "-vf", "select=eq(n\\,123)", "-frames:v", "1", str(dst)
    ], check=True)
    return dst


def generate_segment(mode, index, prompts, style, args):
    cfg = MODES[mode]
    segdir = OUT / mode
    seg = segdir / f"seg{index}.mp4"
    prev = segdir / f"last{index-1}.png"
    segdir.mkdir(parents=True, exist_ok=True)
    if seg.exists() and seg.stat().st_size > 0:
        print(f"[{mode}] seg{index} exists, skip", flush=True)
    else:
        lora = merged_lora(mode, cfg["style"], style) if style else cfg["base"]
        cmd = [str(H3), "-d", str(MODEL), "-p", prompts[index],
               "--width", str(args.width), "--height", str(args.height),
               "--frames", "124", "--steps", str(cfg["steps"]), "--seed", str(args.seed + index),
               "--sampler", "euler", "--lora", str(lora), *cfg["extra"],
               "--vae-bf16", "-o", str(seg)]
        if index > 0:
            if not prev.exists():
                raise SystemExit(f"missing previous last frame: {prev}")
            cmd += ["--first-frame", str(prev)]
        env = os.environ.copy()
        env["H3_PROFILE"] = "1"
        if cfg["shift_env"]:
            env["H3_SIGMA_SHIFT"] = cfg["shift_env"]
        segdir.mkdir(parents=True, exist_ok=True)
        print(f"[{mode}] seg{index}: {prompts[index][:60]!r}", flush=True)
        with open(segdir / f"seg{index}.log", "w") as f:
            p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        if p.returncode != 0 or not seg.exists():
            tail = (segdir / f"seg{index}.log").read_text(errors="replace")[-1200:]
            raise SystemExit(f"[{mode}] seg{index} failed\n{tail}")
    nxt = segdir / f"last{index}.png"
    if not nxt.exists():
        last_frame(seg, nxt)
    log = (segdir / f"seg{index}.log")
    if log.exists():
        for line in log.read_text(errors="replace").splitlines():
            if "GPU Euler denoise" in line or "video VAE decoder" in line:
                print("  " + line.strip(), flush=True)
    return seg


def stitch(mode, segments, out):
    if len(segments) != 6:
        print(f"[{mode}] {len(segments)} segments; skip stitch", flush=True)
        return
    dur = 124 / 24.0
    xf = 0.2
    filter_parts = []
    vprev = "0:v"
    aprev = "0:a"
    for i in range(1, 6):
        offset = i * (dur - xf)
        filter_parts.append(
            f"[{vprev}][{i}:v]xfade=transition=fade:duration={xf}:offset={offset:.6f}[v{i}]"
        )
        filter_parts.append(
            f"[{aprev}][{i}:a]acrossfade=d={xf}:c1=tri:c2=tri[a{i}]"
        )
        vprev, aprev = f"v{i}", f"a{i}"
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    for s in segments:
        cmd += ["-i", str(s)]
    cmd += ["-filter_complex", ";".join(filter_parts),
            "-map", f"[{vprev}]", "-map", f"[{aprev}]",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
            "-t", "30", str(out)]
    print(f"[{mode}] stitch -> {out}", flush=True)
    subprocess.run(cmd, check=True)


def style_list(spec, n):
    if not spec:
        return [None] * n
    parts = spec.split(",")
    if len(parts) == 1:
        parts *= n
    if len(parts) != n:
        raise SystemExit("--styles needs 1 or N entries")
    out = []
    for p in parts:
        p = p.strip()
        if not p or p == "none":
            out.append(None)
        else:
            name, _, scale = p.partition(":")
            if name not in STYLES:
                raise SystemExit(f"unknown style {name}")
            out.append([(name, float(scale or "1"))])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["3step", "8step", "both"], default="both")
    ap.add_argument("--segments", type=int, default=6)
    ap.add_argument("--width", type=int, default=864)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--seed", type=int, default=8301)
    ap.add_argument("--prompts", help="JSON array of prompts (default: built-in fox story)")
    ap.add_argument("--style", help="override style for 3step, e.g. camera:0.8 or none")
    ap.add_argument("--styles", help="per-segment styles, comma-separated")
    ap.add_argument("--limit", type=int, default=0, help="only first N segments (pilot)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    prompts = PROMPTS
    if args.prompts:
        prompts = json.loads(Path(args.prompts).read_text())
    n = min(args.segments, len(prompts))
    styles = style_list(args.styles, n)
    modes = ["3step", "8step"] if args.mode == "both" else [args.mode]
    runs = args.limit if args.limit else n
    for mode in modes:
        cfg = MODES[mode]
        mode_styles = styles
        if args.styles is None and args.style is not None:
            s = None if args.style in ("none", "") else [(args.style.split(":")[0], float(args.style.split(":")[1] if ":" in args.style else 1))]
            mode_styles = [s] * n
        if args.styles is None and args.style is None:
            default = None if cfg["style"] in (None, "none") else [
                (cfg["style"].split(":")[0], float(cfg["style"].split(":")[1] if ":" in cfg["style"] else 1))
            ]
            mode_styles = [default] * n
        print(f"== {mode}: {runs} segments, styles={mode_styles[:runs]}", flush=True)
        segs = []
        for i in range(runs):
            if args.dry_run:
                print(f"[dry] {mode} seg{i}: lora={merged_lora(mode, '', mode_styles[i]) if mode_styles[i] else cfg['base']}", flush=True)
                continue
            segs.append(generate_segment(mode, i, prompts, mode_styles[i], args))
        if not args.dry_run and runs == n:
            stitch(mode, segs, OUT / f"film_{mode}_30s.mp4")


if __name__ == "__main__":
    main()
