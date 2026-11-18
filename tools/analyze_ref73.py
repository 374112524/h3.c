#!/usr/bin/env python3
"""任务 2 分析：续写首帧贴合度 + 速度对比。

对每个 B 段：取第 0 帧，与参考素材的最后一帧比 PSNR / 结构相关。
对 C/D 段：只报耗时与首帧一致性（相对 C1）。
"""
import glob
import json
import os
import subprocess
import sys

import numpy as np

FF = "/opt/homebrew/bin/ffmpeg"
FP = "/opt/homebrew/bin/ffprobe"


def frame_at(path, n=0):
    """取第 n 帧为 RGB numpy。"""
    sel = f"select=eq(n\\,{n})"
    r = subprocess.run([FF, "-v", "error", "-i", path, "-vf", sel,
                        "-fps_mode", "passthrough", "-frames:v", "1",
                        "-f", "image2pipe", "-pix_fmt", "rgb24", "-vcodec", "ppm", "-"],
                       capture_output=True)
    d = r.stdout
    if d[:2] != b"P6":
        return None
    nl1 = d.index(b"\n", 0); nl2 = d.index(b"\n", nl1 + 1)
    w, h = map(int, d[nl1 + 1:nl2].split())
    nl3 = d.index(b"\n", nl2 + 1)
    s = nl3 + 1
    return np.frombuffer(d[s:s + w * h * 3], dtype=np.uint8).reshape(h, w, 3)


def last_frame(path):
    p = subprocess.run([FP, "-v", "error", "-count_frames", "-select_streams", "v:0",
                        "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", path],
                       capture_output=True, text=True)
    try:
        n = int(p.stdout.strip().split(",")[0])
    except Exception:
        n = 1
    return frame_at(path, max(0, n - 1))


def psnr(a, b):
    if a is None or b is None or a.shape != b.shape:
        return None
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse <= 0 else float(10 * np.log10(255.0 * 255.0 / mse))


def corr(a, b):
    if a is None or b is None or a.shape != b.shape:
        return None
    x = a.astype(np.float64).ravel(); y = b.astype(np.float64).ravel()
    x -= x.mean(); y -= y.mean()
    d = np.sqrt((x @ x) * (y @ y))
    return float(x @ y / d) if d > 0 else 0.0


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "outputs/ref73"
    log = os.path.join(d, "run.log")
    times = {}
    logs = [log, os.path.join(d, "run_btail.log")]
    for lg in logs:
        if not os.path.exists(lg):
            continue
        for line in open(lg, errors="ignore"):
            if line.startswith("=== ") and " rc=" in line:
                parts = line.split()
                tag = parts[1]
                for tok in parts:
                    if tok.endswith("s") and tok[:-1].isdigit():
                        times[tag] = int(tok[:-1])

    refs = {}
    if os.path.exists(f"{d}/tail_1.png"):
        refs["B1_tail1_image"] = frame_at(f"{d}/tail_1.png", 0)
    for k in (5, 10, 20):
        p = f"{d}/tail_{k}.mp4"
        if os.path.exists(p):
            refs[f"B_tail{k}_video"] = last_frame(p)
    if "C1_img1" in times:
        refs["C2_img2"] = frame_at(f"{d}/C1_img1.mp4", 0)
        refs["C3_img3"] = frame_at(f"{d}/C1_img1.mp4", 0)
        refs["D1_audio3s"] = frame_at(f"{d}/C1_img1.mp4", 0)

    print(f"{'段':20} {'耗时':>7} {'首帧PSNR':>9} {'首帧相关':>9}  说明")
    print("-" * 68)
    for tag in sorted(times):
        mp4 = f"{d}/{tag}.mp4"
        f0 = frame_at(mp4, 0) if os.path.exists(mp4) else None
        ref = refs.get(tag)
        p = psnr(f0, ref); c = corr(f0, ref)
        note = ""
        if tag == "A_base":
            note = "基准段"
        elif ref is None:
            note = "无对应参考"
        print(f"{tag:20} {times[tag]:6d}s "
              f"{(f'{p:.2f}' if p is not None else '   -  '):>9} "
              f"{(f'{c:.4f}' if c is not None else '   -  '):>9}  {note}")


if __name__ == "__main__":
    main()
