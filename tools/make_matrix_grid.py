#!/usr/bin/env python3
"""从矩阵产物生成对比图：每个内容一张 2×2（模型 × 配方）+ 一张总览。

用法：python make_matrix_grid.py DIR [--frame 28]
"""
import argparse
import glob
import os
import subprocess

from PIL import Image, ImageDraw, ImageFont

FFMPEG = "/opt/homebrew/bin/ffmpeg"


def grab(mp4, n, tmpdir="/tmp/_mg"):
    os.makedirs(tmpdir, exist_ok=True)
    out = os.path.join(tmpdir, os.path.basename(mp4) + f"_{n}.png")
    subprocess.run([FFMPEG, "-y", "-v", "error", "-i", mp4,
                    "-vf", f"select=eq(n\\,{n})", "-vframes", "1", out],
                   capture_output=True)
    return Image.open(out).convert("RGB") if os.path.exists(out) else None


def label(dr, xy, text, color=(255, 255, 255)):
    dr.rectangle([xy[0] - 2, xy[1] - 1, xy[0] + len(text) * 7 + 4, xy[1] + 14], fill=(0, 0, 0))
    dr.text(xy, text, fill=color)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--frame", type=int, default=28)
    ap.add_argument("--suffix", default="_2pass")
    args = ap.parse_args()

    contents = ["portrait", "action", "anime", "fastmotion"]
    combos = [("sing", "turbo4"), ("sing", "flex6"), ("base", "turbo4"), ("base", "flex6")]
    tiles = {}
    for c in contents:
        for m, r in combos:
            p = os.path.join(args.dir, f"{c}_{m}_{r}{args.suffix}.mp4")
            if os.path.exists(p):
                im = grab(p, args.frame)
                if im:
                    tiles[(c, m, r)] = im

    if not tiles:
        raise SystemExit("没有可用产物")

    tw, th = next(iter(tiles.values())).size
    scale = 0.42
    sw, sh = int(tw * scale), int(th * scale)

    # 每个内容一张 2x2（行=模型，列=配方）
    for c in contents:
        if not any((c, m, r) in tiles for m, r in combos):
            continue
        canvas = Image.new("RGB", (sw * 2, (sh + 20) * 2), (14, 14, 16))
        dr = ImageDraw.Draw(canvas)
        for i, (m, r) in enumerate(combos):
            im = tiles.get((c, m, r))
            x = (i % 2) * sw
            y = (i // 2) * (sh + 20)
            if im:
                canvas.paste(im.resize((sw, sh), Image.LANCZOS), (x, y + 20))
            label(dr, (x + 6, y + 4), f"{m} · {r}")
        canvas.save(os.path.join(args.dir, f"grid_{c}.png"))
        print(f"  grid_{c}.png")

    # 总览：4 行内容 × 4 列组合
    canvas = Image.new("RGB", (sw * 4, (sh + 20) * 4), (14, 14, 16))
    dr = ImageDraw.Draw(canvas)
    for row, c in enumerate(contents):
        for col, (m, r) in enumerate(combos):
            im = tiles.get((c, m, r))
            x, y = col * sw, row * (sh + 20)
            if im:
                canvas.paste(im.resize((sw, sh), Image.LANCZOS), (x, y + 20))
            label(dr, (x + 6, y + 4), f"{c} | {m} · {r}", (220, 220, 120))
    canvas.save(os.path.join(args.dir, f"grid_all{args.suffix}.png"))
    print(f"  grid_all{args.suffix}.png")


if __name__ == "__main__":
    main()
