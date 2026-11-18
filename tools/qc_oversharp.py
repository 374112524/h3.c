#!/usr/bin/env python3
"""过锐（over-sharpening）检测：不看单一锐度值，而是查"锐"是细节还是边缘超调。

判据来源（项目既有结论）：锐度指标会被边缘过冲骗，必须配合 FFT 高频 /
往返 PSNR 一起看。本脚本一次给出六类指标：

  1. lap_var      拉普拉斯方差（经典锐度，越高越"锐"）
  2. hf_ratio     FFT 径向高频能量占比（>0.25 cyc/px）——真细节在这
  3. overshoot    边缘过冲率与幅度：沿梯度方向取剖面，检查亮侧峰值是否
                  超出两侧平台（真锐化核的振铃特征）
  4. halo         边缘外侧 2–4 px 的亮度反转强度
  5. roundtrip    降 2× 再升回的 PSNR——假高频会在这里掉分
  6. clip         高光/暗部截断率（过锐常伴随高光溢出）

用法：
  python qc_oversharp.py DIR [DIR ...] [--frames 12] [--json out.json]
DIR 内是 --frames-dir 产出的 frame-XXXX.ppm。
"""
import argparse
import glob
import json
import os
import sys

import numpy as np


def read_ppm(path):
    with open(path, "rb") as f:
        data = f.read()
    parts = data.split(b"\n", 3)
    if parts[0] != b"P6":
        raise ValueError(f"{path}: not P6")
    w, h = map(int, parts[1].split())
    return np.frombuffer(parts[3], dtype=np.uint8)[: w * h * 3].reshape(h, w, 3)


def gray(rgb):
    return (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)


def lap_var(g):
    """3x3 拉普拉斯方差（只取内部像素，避开边界）。"""
    k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    h, w = g.shape
    out = np.zeros((h - 2, w - 2), dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            if k[dy, dx]:
                out += k[dy, dx] * g[dy:dy + h - 2, dx:dx + w - 2]
    return float(np.var(out))


def hf_ratio(g, cut=0.25):
    """径向高频能量占比：|F|^2 在 r>cut 的环带内占全图比例（去掉直流）。"""
    h, w = g.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    f = np.fft.rfft2((g - g.mean()) * win)
    p = np.abs(f) ** 2
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2)
    tot = p.sum()
    if tot <= 0:
        return 0.0
    return float(p[r > cut].sum() / tot)


def edge_profiles(g, n_samples=9000, seed=0):
    """取梯度最强的像素，返回水平/垂直方向的 11 点剖面（中心 index 5 对齐边缘）。

    11 点而非 9 点，是为了把「远平台」和「近边缘」分开：
      p[0:3] 左远平台 | p[3:5] 左近边缘 | p[5] 边缘 | p[6:8] 右近边缘 | p[8:11] 右远平台
    过冲只允许在「近边缘」与「远平台」之间比较，避免把正常过渡带误判成超调。
    """
    h, w = g.shape
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    mag = np.hypot(gx, gy)
    inner = mag[8:-8, 8:-8]
    thr = np.percentile(inner, 98.5)
    ys, xs = np.where(mag[8:-8, 8:-8] >= thr)
    ys = ys + 8
    xs = xs + 8
    if len(ys) == 0:
        return None, None
    rng = np.random.default_rng(seed)
    if len(ys) > n_samples:
        pick = rng.choice(len(ys), n_samples, replace=False)
        ys, xs = ys[pick], xs[pick]
    horiz = np.stack([g[ys, xs + d] for d in range(-5, 6)], axis=1)
    vert = np.stack([g[ys + d, xs] for d in range(-5, 6)], axis=1)
    return horiz, vert


def _normalize(prof, min_step, max_flat=0.12):
    """统一成「左暗右亮」，只保留真正的阶跃边缘。

    两道筛选：
      1. |step| >= min_step —— 不是弱边
      2. 两侧远平台足够平（std/step < max_flat）—— 排除毛发/雪粒这类纹理点，
         它们的 11 px 剖面跨了多个纹理周期，会把纹理峰误判成振铃
    """
    left = prof[:, 0:3].mean(axis=1)
    right = prof[:, 8:11].mean(axis=1)
    step = right - left
    lstd = prof[:, 0:3].std(axis=1)
    rstd = prof[:, 8:11].std(axis=1)
    keep = (np.abs(step) >= min_step) & (np.maximum(lstd, rstd) <= max_flat * np.abs(step))
    if not keep.any():
        return None, None
    p = prof[keep]
    s = step[keep]
    flip = s < 0
    p = np.where(flip[:, None], p[:, ::-1], p)
    return p, np.abs(s)


def overshoot_stats(prof, min_step=18.0):
    """过冲率 / 中位幅度 / P95 幅度。

    严格定义：亮侧取紧邻边缘的 p[6:8] 与右远平台 p[8:11] 比，
    暗侧取 p[3:5] 与左远平台 p[0:3] 比。超出量 / step 即过冲幅度。
    正常重采样（Lanczos/vImage）也会有 1–2% 的轻微超调；>5% 才算可见振铃。
    """
    if prof is None or len(prof) == 0:
        return 0.0, 0.0, 0.0
    p, s = _normalize(prof, min_step)
    if p is None:
        return 0.0, 0.0, 0.0
    plat_lo = p[:, 0:3].mean(axis=1)
    plat_hi = p[:, 8:11].mean(axis=1)
    over_hi = np.clip(p[:, 6:8].max(axis=1) - plat_hi, 0, None)
    over_lo = np.clip(plat_lo - p[:, 3:5].min(axis=1), 0, None)
    amp = np.maximum(over_hi, over_lo) / np.maximum(s, 1e-6)
    rate = float(np.mean(amp > 0.05))
    return rate, float(np.median(amp)), float(np.percentile(amp, 95))


def halo_stats(prof, min_step=18.0):
    """光环（halo）：边缘外侧远平台相对更外侧的偏离。

    取 p[8] vs p[9:11]（亮侧）、p[2] vs p[0:2]（暗侧）。真光环是「紧贴边缘的
    平台被抬起/压暗，越往外越回归」，故用内平台减外平台的正向部分衡量。
    """
    if prof is None or len(prof) == 0:
        return 0.0
    p, s = _normalize(prof, min_step)
    if p is None:
        return 0.0
    hi_halo = np.clip(p[:, 8] - p[:, 9:11].mean(axis=1), 0, None)
    lo_halo = np.clip(p[:, 0:2].mean(axis=1) - p[:, 2], 0, None)
    return float(np.median(np.maximum(hi_halo, lo_halo) / np.maximum(s, 1e-6)))


def roundtrip_psnr(g, factor=2):
    """降 factor 倍（area）再双线性升回，与原图的 PSNR。假高频在此掉分。"""
    h, w = g.shape
    hh, ww = h // factor, w // factor
    small = g[: hh * factor, : ww * factor].reshape(hh, factor, ww, factor).mean(axis=(1, 3))
    # 双线性放大
    yi = np.linspace(0, hh - 1, h)
    xi = np.linspace(0, ww - 1, w)
    y0 = np.floor(yi).astype(int).clip(0, hh - 2)
    x0 = np.floor(xi).astype(int).clip(0, ww - 2)
    fy = (yi - y0)[:, None]
    fx = (xi - x0)[None, :]
    a = small[y0][:, x0]
    b = small[y0][:, x0 + 1]
    c = small[y0 + 1][:, x0]
    d = small[y0 + 1][:, x0 + 1]
    up = (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy
    ref = g[: hh * factor, : ww * factor]
    mse = float(np.mean((ref - up) ** 2))
    return 99.0 if mse <= 0 else float(10 * np.log10(255.0 * 255.0 / mse))


def grad_ratio(g):
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    mag = np.hypot(gx, gy)
    p50 = float(np.percentile(mag, 50))
    p99 = float(np.percentile(mag, 99))
    return p99 / p50 if p50 > 0 else 0.0


def analyze_dir(d, max_frames=12):
    files = sorted(glob.glob(os.path.join(d, "frame-*.ppm")))
    if not files:
        raise SystemExit(f"{d}: 没有 frame-*.ppm")
    step = max(1, len(files) // max_frames)
    picks = files[::step][:max_frames]
    acc = {k: [] for k in
           ("lap", "hf", "ov_rate", "ov_amp", "ov_p95", "halo", "rt", "grad", "clip_hi", "clip_lo")}
    for p in picks:
        rgb = read_ppm(p)
        g = gray(rgb)
        acc["lap"].append(lap_var(g))
        acc["hf"].append(hf_ratio(g))
        hz, vt = edge_profiles(g)
        for prof in (hz, vt):
            r, a, p95 = overshoot_stats(prof)
            acc["ov_rate"].append(r)
            acc["ov_amp"].append(a)
            acc["ov_p95"].append(p95)
            acc["halo"].append(halo_stats(prof))
        acc["rt"].append(roundtrip_psnr(g))
        acc["grad"].append(grad_ratio(g))
        acc["clip_hi"].append(float(np.mean(rgb >= 253)))
        acc["clip_lo"].append(float(np.mean(rgb <= 2)))
    med = lambda k: float(np.median(acc[k])) if acc[k] else 0.0
    # 帧间高频变异（闪烁风险）
    hf = np.array(acc["hf"])
    flicker = float(np.std(hf) / np.mean(hf)) if hf.mean() > 0 else 0.0
    return dict(dir=d, frames=len(picks),
                lap_var=med("lap"), hf_ratio=med("hf"),
                overshoot_rate=med("ov_rate"), overshoot_amp=med("ov_amp"),
                overshoot_p95=med("ov_p95"), halo=med("halo"),
                roundtrip_psnr=med("rt"), grad_p99_p50=med("grad"),
                clip_hi=med("clip_hi"), clip_lo=med("clip_lo"),
                hf_flicker=flicker)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--json", help="把结果写成 JSON")
    args = ap.parse_args()
    rows = [analyze_dir(d, args.frames) for d in args.dirs]
    if args.json:
        json.dump(rows, open(args.json, "w"), indent=2)

    hdr = (f"{'组':22} {'lap_var':>9} {'hf%':>7} {'过冲率':>7} {'过冲幅':>7} "
           f"{'过冲P95':>8} {'halo':>7} {'往返PSNR':>9} {'P99/P50':>8} {'clip%':>7} {'闪烁':>6}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        name = os.path.basename(r["dir"].rstrip("/"))
        print(f"{name:22} {r['lap_var']:9.1f} {r['hf_ratio']*100:6.2f}% "
              f"{r['overshoot_rate']*100:6.1f}% {r['overshoot_amp']*100:6.1f}% "
              f"{r['overshoot_p95']*100:7.1f}% {r['halo']*100:6.2f}% "
              f"{r['roundtrip_psnr']:9.2f} {r['grad_p99_p50']:8.1f} "
              f"{(r['clip_hi']+r['clip_lo'])*100:6.2f}% {r['hf_flicker']:6.3f}")


if __name__ == "__main__":
    main()
