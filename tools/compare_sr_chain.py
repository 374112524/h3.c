#!/usr/bin/env python3
"""对照新旧超分链路：同种子同 prompt 的旧 u8 链路（outputs/vtsr/e2e）vs
新 f32 链路。先验证主片一致（排除生成侧差异），再比 4x 文件的锐度/高频/
平滑区色阶。用法: python3 tools/compare_sr_chain.py"""
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

OLD = Path("outputs/vtsr/e2e")
NEW = Path("/tmp/sr_verify")
W = Path("/tmp/sr_verify/cmp")
W.mkdir(exist_ok=True)
FF = "/opt/homebrew/bin/ffmpeg"


def frame(mp4, index, tag):
    png = W / f"{tag}_f{index}.png"
    subprocess.run([FF, "-y", "-loglevel", "error", "-i", str(mp4),
                    "-vf", f"select=eq(n\\,{index})", "-frames:v", "1",
                    str(png)], check=True)
    return np.asarray(Image.open(png).convert("RGB"))


def metrics(rgb):
    g = np.asarray(Image.fromarray(rgb).convert("L"), dtype=np.float32) / 255.0
    lap = (-4.0 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1]
           + g[1:-1, :-2] + g[1:-1, 2:])
    blur = np.asarray(Image.fromarray(rgb).convert("L").filter(
        ImageFilter.GaussianBlur(1.2)), dtype=np.float32) / 255.0
    return dict(sharp=float(lap.var()),
                hf_rms=float(np.sqrt(np.mean((g - blur) ** 2))))


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def smooth_levels(rgb):
    """平滑区（梯度小的区域）的 luma 色阶数：banding 的代理指标。"""
    g = np.asarray(Image.fromarray(rgb).convert("L"), dtype=np.float32)
    gx = np.abs(np.diff(g, axis=1))[:-1, :]
    gy = np.abs(np.diff(g, axis=0))[:, :-1]
    mask = (gx < 2) & (gy < 2)
    return int(len(np.unique(g[:-1, :-1][mask])))


print("== 主片一致性（新 f32 run vs 旧 run，应逐位或近逐位一致） ==")
for i in (0, 10):
    a = frame(OLD / "clip.mp4", i, "old_main")
    b = frame(NEW / "clip_f32_420.mp4", i, "new_main")
    print(f"frame {i:2d}: PSNR = {psnr(a, b):.2f} dB")

print("\n== 4x 文件对照 ==")
for i in (0, 5, 10):
    old = frame(OLD / "clip_hq4x.mp4", i, "old_sr")
    a = frame(NEW / "clip_f32_420_hq4x.mp4", i, "new420")
    b = frame(NEW / "clip_f32_10bit_hq4x.mp4", i, "new10")
    mo, ma, mb = metrics(old), metrics(a), metrics(b)
    print(f"frame {i:2d}:")
    print(f"  旧u8链路  crf18 420: sharp={mo['sharp']:.6f} hf={mo['hf_rms']:.5f} "
          f"smooth_levels={smooth_levels(old)}")
    print(f"  新f32链路 crf18 420: sharp={ma['sharp']:.6f} hf={ma['hf_rms']:.5f} "
          f"smooth_levels={smooth_levels(a)}  vs旧 PSNR={psnr(old, a):.2f} dB")
    print(f"  新f32链路 crf4 10bit444: sharp={mb['sharp']:.6f} hf={mb['hf_rms']:.5f} "
          f"smooth_levels={smooth_levels(b)}  vs旧 PSNR={psnr(old, b):.2f} dB")

for name, p in [("旧 crf18 420", OLD / "clip_hq4x.mp4"),
                ("新 crf18 420", NEW / "clip_f32_420_hq4x.mp4"),
                ("新 crf4 10bit444", NEW / "clip_f32_10bit_hq4x.mp4")]:
    probe = subprocess.run([FF, "-i", str(p)], capture_output=True, text=True)
    line = [l.strip() for l in probe.stderr.splitlines() if "Video:" in l]
    print(f"{name}: {p.stat().st_size/1e6:.2f} MB | {line[0] if line else '?'}")