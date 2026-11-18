#!/usr/bin/env python3
"""批量分析矩阵对比的成片：锐度 / 对比 / 运动 / 亮度 / 饱和度 / 暗部占比。

用法：
  python analyze_matrix.py DIR [--json out.json]
DIR 下是 *_2pass.mp4 / *_1pass.mp4。
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

FFMPEG = "/opt/homebrew/bin/ffmpeg"


def frames_of(mp4, want=14):
    """抽帧为 numpy（RGB uint8），返回列表。"""
    probe = subprocess.run(
        [FFMPEG.replace("ffmpeg", "ffprobe"), "-v", "error", "-select_streams", "v:0",
         "-count_frames", "-show_entries", "stream=nb_read_frames",
         "-of", "csv=p=0", mp4], capture_output=True, text=True)
    total = 56
    try:
        total = int(probe.stdout.strip().split(",")[0])
    except Exception:
        pass
    step = max(1, total // want)
    sel = "+".join(f"eq(n\\,{i})" for i in range(0, total, step))
    out = subprocess.run(
        [FFMPEG, "-v", "error", "-i", mp4, "-vf", f"select='{sel}'",
         "-fps_mode", "passthrough", "-f", "image2pipe", "-pix_fmt", "rgb24",
         "-vcodec", "ppm", "-"],
        capture_output=True)
    data = out.stdout
    frames = []
    pos = 0
    while pos < len(data):
        # P6\n<w> <h>\n255\n
        if data[pos:pos + 2] != b"P6":
            break
        nl1 = data.index(b"\n", pos)
        nl2 = data.index(b"\n", nl1 + 1)
        w, h = map(int, data[nl1 + 1:nl2].split())
        nl3 = data.index(b"\n", nl2 + 1)
        start = nl3 + 1
        n = w * h * 3
        frames.append(np.frombuffer(data[start:start + n], dtype=np.uint8).reshape(h, w, 3))
        pos = start + n
    return frames


def gray(rgb):
    return (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)


def lap_var(g):
    k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    h, w = g.shape
    out = np.zeros((h - 2, w - 2), dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            if k[dy, dx]:
                out += k[dy, dx] * g[dy:dy + h - 2, dx:dx + w - 2]
    return float(np.var(out))


def saturation(rgb):
    a = rgb.astype(np.float32)
    mx = a.max(axis=2)
    mn = a.min(axis=2)
    return float(np.mean((mx - mn) / np.maximum(mx, 1.0)))


def analyze(mp4):
    fr = frames_of(mp4)
    if not fr:
        return None
    gs = [gray(f) for f in fr]
    laps = [lap_var(g) for g in gs]
    cont = [float(g.std()) for g in gs]
    luma = [float(g.mean()) for g in gs]
    sats = [saturation(f) for f in fr]
    dark = [float(np.mean(g < 30)) for g in gs]
    motion = [float(np.mean(np.abs(gs[i + 1] - gs[i]))) for i in range(len(gs) - 1)]
    # 运动突变：相邻运动量之差的最大值（剧烈运动里的跳变）
    jumps = [abs(motion[i + 1] - motion[i]) for i in range(len(motion) - 1)]
    return dict(
        file=os.path.basename(mp4), frames=len(fr),
        sharp=float(np.median(laps)), contrast=float(np.median(cont)),
        luma=float(np.median(luma)), sat=float(np.median(sats)),
        dark=float(np.median(dark)) * 100,
        motion=float(np.median(motion)) if motion else 0.0,
        motion_max=float(np.max(motion)) if motion else 0.0,
        motion_jump=float(np.max(jumps)) if jumps else 0.0,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--json")
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.dir, "*.mp4")))
    rows = []
    for f in files:
        r = analyze(f)
        if r:
            rows.append(r)
            print(f"  {r['file']}", flush=True)
    if args.json:
        json.dump(rows, open(args.json, "w"), indent=2)

    hdr = f"{'组':34} {'锐度':>8} {'对比':>7} {'亮度':>7} {'饱和':>7} {'暗部%':>7} {'运动':>7} {'运动峰':>7} {'跳变':>6}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['file'][:-4]:34} {r['sharp']:8.1f} {r['contrast']:7.1f} {r['luma']:7.1f} "
              f"{r['sat']:7.3f} {r['dark']:7.2f} {r['motion']:7.2f} {r['motion_max']:7.2f} {r['motion_jump']:6.2f}")


if __name__ == "__main__":
    main()
