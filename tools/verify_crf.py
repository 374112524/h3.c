#!/usr/bin/env python3
"""验证 README 的 CRF 结论：HQ 4x 无损帧经 pipeline 同款编码（libx264 fast,
yuv420p）后，边缘锐度保留率随 CRF 的变化。参照帧 out_hq_4x.png 即 README
测量用的 864x480 -> 3456x1920 帧。指标与 tools/qc_oversharp.py 一致：
lap_var（拉普拉斯方差）与 hf_ratio（FFT >0.25 cyc/px 能量占比）。"""
import os
import subprocess
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from qc_oversharp import gray, lap_var, hf_ratio

REF = "outputs/vtsr/hq_from480_4x.png"
WORK = "/tmp/crf_verify"
os.makedirs(WORK, exist_ok=True)

ref = np.asarray(Image.open(REF).convert("RGB"))
g = gray(ref)
ref_lap = lap_var(g)
ref_hf = hf_ratio(g)
print(f"reference {ref.shape[1]}x{ref.shape[0]}  lap_var={ref_lap:.1f}  hf={ref_hf*100:.2f}%")

rows = []
for crf in (18, 12, 10):
    mp4 = f"{WORK}/crf{crf}.mp4"
    png = f"{WORK}/crf{crf}.png"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{ref.shape[1]}x{ref.shape[0]}", "-framerate", "24",
        "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-preset", "fast", "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", mp4,
    ], input=ref.tobytes(), check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp4,
                    "-frames:v", "1", png], check=True)
    dec = np.asarray(Image.open(png).convert("RGB"))
    dg = gray(dec)
    lap = lap_var(dg)
    hf = hf_ratio(dg)
    mse = float(np.mean((ref.astype(np.float32) - dec.astype(np.float32)) ** 2))
    psnr = 10 * np.log10(255.0 * 255.0 / mse)
    size = os.path.getsize(mp4)
    rows.append((crf, lap / ref_lap, hf / ref_hf, psnr, size))
    print(f"CRF {crf:2d}: lap_retention={lap/ref_lap*100:5.1f}%  "
          f"hf_retention={hf/ref_hf*100:5.1f}%  psnr={psnr:5.2f} dB  "
          f"size={size/1e6:.2f} MB")

base = rows[0][4]
print("file size relative to CRF18: " +
      ", ".join(f"CRF{c}={s/base:.1f}x" for c, _, _, _, s in rows))