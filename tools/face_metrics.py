#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""脸部清晰度：在**固定 ROI**（按参考图定一次）里量锐度与高频，顺带全画面。

为什么不自动找脸：肤色阈值在木地板/暖光道场里会把整面墙并成一块（实测最大连通域
占 37% 画幅），自动框不可信。ref2va 段 f0 贴近参考图、镜头固定时构图漂移很小，
**按参考图定一次 ROI、全段沿用**更稳；换机位就重新定。

指标（ROI 缩放到 128×128 再算，便于跨分辨率比较）：
  lap   拉普拉斯方差（锐度，越大越锐）
  hf    高频占比 = 半径 > 0.25·Nyquist 的 FFT 能量 / 总能量
  y     平均亮度（顺带看整段有没有变暗）

用法：
    python face_metrics.py --dir A_ppm B_ppm --roi 0.42,0.14,0.54,0.30 \
        [--json out.json] [--montage m.png] [--stride 2]
"""
import argparse
import glob
import json
import os

import numpy as np
from PIL import Image, ImageDraw


def read_ppm(path):
    with open(path, "rb") as f:
        data = f.read()
    pos = 2
    fields = []
    while len(fields) < 3:
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            while data[pos:pos + 1] != b"\n":
                pos += 1
            continue
        start = pos
        while not data[pos:pos + 1].isspace():
            pos += 1
        fields.append(int(data[start:pos]))
    pos += 1
    w, h, _ = fields
    arr = np.frombuffer(data[pos:pos + w * h * 3], dtype=np.uint8)
    return arr[: w * h * 3].reshape(h, w, 3)


def metrics(rgb):
    """锐度 / 高频 / 亮度；尺度归一化到 128×128。"""
    g = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    g = np.asarray(Image.fromarray(g.astype(np.uint8)).resize((128, 128), Image.BILINEAR),
                   dtype=np.float32)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    spec = np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean()))) ** 2
    hh, ww = spec.shape
    yy, xx = np.mgrid[0:hh, 0:ww]
    rad = np.sqrt(((yy - hh / 2) / (hh / 2)) ** 2 + ((xx - ww / 2) / (ww / 2)) ** 2)
    hf = spec[rad > 0.25].sum() / (spec.sum() + 1e-9)
    return dict(lap=float(lap.var()), hf=float(hf), y=float(g.mean()))


def roi_box(shape, roi):
    h, w = shape[:2]
    x0, y0, x1, y1 = roi
    return int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)


def run_dir(d, roi, stride=2, crops=None, max_crops=6):
    files = sorted(glob.glob(os.path.join(d, "frame-*.ppm")))[::stride]
    rows = []
    for p in files:
        rgb = read_ppm(p)
        x0, y0, x1, y1 = roi_box(rgb.shape, roi)
        m = metrics(rgb[y0:y1, x0:x1])
        full = metrics(rgb)
        m.update(frame=os.path.basename(p), full_lap=full["lap"], full_hf=full["hf"])
        rows.append(m)
        if crops is not None and len(crops) < max_crops:
            crops.append((os.path.basename(os.path.dirname(p)), rgb[y0:y1, x0:x1]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", nargs="+", required=True, help="PPM 目录（可多个）")
    ap.add_argument("--roi", required=True, help="归一化脸框 x0,y0,x1,y1（按参考图定）")
    ap.add_argument("--stride", type=int, default=2, help="每 N 帧取一帧，默认 2")
    ap.add_argument("--json", default="")
    ap.add_argument("--montage", default="", help="各组脸裁剪并排图")
    a = ap.parse_args()
    roi = [float(v) for v in a.roi.split(",")]
    assert len(roi) == 4, "--roi 要 4 个数"

    out, crops = {}, []
    print(f"{'组':16}{'n':>4}{'脸 lap':>10}{'脸 hf':>9}{'脸 Y':>7}"
          f"{'全图 lap':>10}{'全图 hf':>9}")
    for d in a.dir:
        rows = run_dir(d, roi, a.stride, crops if a.montage else None)
        if not rows:
            print(f"{os.path.basename(d):16} 无帧，跳过")
            continue
        name = os.path.basename(d)
        agg = dict(
            n=len(rows),
            lap_med=float(np.median([r["lap"] for r in rows])),
            hf_med=float(np.median([r["hf"] for r in rows])),
            y_med=float(np.median([r["y"] for r in rows])),
            full_lap_med=float(np.median([r["full_lap"] for r in rows])),
            full_hf_med=float(np.median([r["full_hf"] for r in rows])),
        )
        out[name] = agg
        print(f"{name:16}{agg['n']:>4}{agg['lap_med']:>10.1f}{agg['hf_med']:>9.4f}"
              f"{agg['y_med']:>7.1f}{agg['full_lap_med']:>10.1f}{agg['full_hf_med']:>9.4f}")

    if a.montage and crops:
        cell = 200
        canvas = Image.new("RGB", (cell * len(crops) + 8 * (len(crops) + 1), cell + 28),
                           (24, 24, 26))
        dr = ImageDraw.Draw(canvas)
        for k, (name, crop) in enumerate(crops):
            im = Image.fromarray(crop).convert("RGB").resize((cell, cell), Image.LANCZOS)
            x = 8 + k * (cell + 8)
            canvas.paste(im, (x, 8))
            dr.text((x + 2, cell + 10), name, fill=(230, 230, 235))
        canvas.save(a.montage)
        print("montage →", a.montage)

    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        print("json →", a.json)


if __name__ == "__main__":
    main()
