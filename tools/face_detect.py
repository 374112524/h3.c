#!/usr/bin/env python3
"""按**检测到的脸框**量脸部锐度——跨景别可比的脸部指标。

为什么不能用手工固定 ROI：同一个相对框在不同景别里装的是不同东西。
远景段脸只占框的 20%，其余是纸窗和木墙；近景段脸占 70%。框内 laplacian
方差比的是"整块画面纹理"，不是"脸有多清楚"——实测同一批片里远景组的
lap 反而最高，就是背景（亮纸窗、匾额文字）拉上去的。

这里先检测脸、把脸缩到固定 128×128 再算，尺度与背景占比都被归一化。
检测用 OpenCV Haar（frontalface_default）：
  - 只取面积最大的框（多人时取主脸）
  - 检不到就跳过该帧，最后报检出率 —— **检出率太低（<60%）说明这批不可比**，
    不是"没糊"，是量具失灵

用法：
    python tools/face_detect.py --dir A_ppm B_ppm ... [--json out.json]
    python tools/face_detect.py --dir E_ppm --montage faces.png
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from face_metrics import metrics, read_ppm  # noqa: E402

import cv2  # noqa: E402

CASCADE = cv2.CascadeClassifier(
    os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
SIZE = 128


def detect(gray):
    """返回面积最大的脸框 (x, y, w, h)，检不到返回 None。"""
    faces = CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                     minSize=(24, 24))
    if len(faces) == 0:
        return None
    return max(faces, key=lambda f: f[2] * f[3])


def measure_dir(path, stride=1):
    files = sorted(glob.glob(os.path.join(path, "frame-*.ppm")))[::stride]
    rows, misses, boxes = [], 0, []
    for p in files:
        rgb = read_ppm(p)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        box = detect(gray)
        if box is None:
            misses += 1
            continue
        x, y, w, h = box
        # 略扩 8% 把下巴与发际线带进来，再统一缩放
        pad_x, pad_y = int(w * 0.08), int(h * 0.08)
        H, W = rgb.shape[:2]
        x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
        x1, y1 = min(W, x + w + pad_x), min(H, y + h + pad_y)
        crop = rgb[y0:y1, x0:x1]
        if crop.size == 0:
            misses += 1
            continue
        crop = cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        m = metrics(crop)
        m["frame"] = os.path.basename(p)
        m["box"] = [int(x), int(y), int(w), int(h)]
        rows.append(m)
        boxes.append([int(x), int(y), int(w), int(h)])
    return rows, misses, len(files), boxes


def summarize(rows):
    if not rows:
        return {}
    keys = ("lap", "hf", "y", "contrast")
    return {k: float(np.median([r[k] for r in rows])) for k in keys if k in rows[0]}


def montage(path, out, stride=12, n=6):
    """把检出到的脸拼成一张对照图，人眼复核用。"""
    from PIL import Image, ImageDraw
    files = sorted(glob.glob(os.path.join(path, "frame-*.ppm")))[::stride][:n]
    tiles = []
    for p in files:
        rgb = read_ppm(p)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        box = detect(gray)
        if box is None:
            tiles.append((None, os.path.basename(p)))
            continue
        x, y, w, h = box
        H, W = rgb.shape[:2]
        x0, y0 = max(0, x - int(w * .08)), max(0, y - int(h * .08))
        x1, y1 = min(W, x + int(w * 1.08)), min(H, y + int(h * 1.08))
        im = Image.fromarray(rgb[y0:y1, x0:x1]).resize((160, 160), Image.LANCZOS)
        tiles.append((im, os.path.basename(p)))
    pad = 6
    canvas = Image.new("RGB", (160 * len(tiles) + pad * (len(tiles) + 1), 190), (22, 22, 24))
    dr = ImageDraw.Draw(canvas)
    for k, (im, name) in enumerate(tiles):
        x = pad + k * (160 + pad)
        if im is not None:
            canvas.paste(im, (x, pad))
        dr.text((x + 2, 168), name.replace("frame-", "").replace(".ppm", ""),
                fill=(235, 235, 240))
    canvas.save(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", nargs="+", required=True, help="帧目录（PPM）")
    ap.add_argument("--stride", type=int, default=1, help="抽帧步长")
    ap.add_argument("--json", default="", help="落 JSON")
    ap.add_argument("--montage", default="", help="给第一个目录出脸对照图")
    a = ap.parse_args()

    print(f"{'组':<26}{'检出':>8}{'脸 lap':>9}{'脸 hf':>9}{'脸 Y':>7}{'脸 对比':>8}")
    print("-" * 68)
    out = {}
    for d in a.dir:
        rows, miss, total, _ = measure_dir(d, a.stride)
        s = summarize(rows)
        name = os.path.basename(d.rstrip("/"))
        rate = len(rows) / total if total else 0
        if s:
            print(f"{name:<26}{len(rows):>3}/{total:<4}{s['lap']:>9.1f}"
                  f"{s['hf']:>9.4f}{s['y']:>7.1f}{s.get('contrast', 0):>8.1f}")
        else:
            print(f"{name:<26}{0:>3}/{total:<4}{'—':>9}{'—':>9}{'—':>7}{'—':>8}")
        if rate < 0.6:
            print(f"  ⚠️ 检出率 {rate:.0%} < 60%：这批脸框不可比（量具失灵，不是脸更糊）")
        out[name] = {"n": len(rows), "total": total, "detect_rate": round(rate, 3),
                     "median": s}
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        print(f"\n→ {a.json}")
    if a.montage:
        print(f"→ {montage(a.dir[0], a.montage)}")


if __name__ == "__main__":
    main()
