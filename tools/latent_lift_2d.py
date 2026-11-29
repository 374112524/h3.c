#!/usr/bin/env python3
"""二采 lift 默认放大器（minimax_h3_latent_upscaler_2d_conv_v1，2026-11-10 发布）。

两 pass 流程（控制台「一采 → node lift → 二采尾」与 shell 配方）的默认 lift。
网络是 2D backbone（Conv2d + 时序 Conv1d），全 1.1–4.0× 覆盖，带 6 档锐度
（--sharpness，默认 1 = 最贴近参考）。旧 3D 版（skill 的 latent_lift.py）仍可用
H3_LIFT_SCRIPT 指回去；精确 2× 下两者交付同级（2026-11-18 A/B：SSIM 0.957）。

网络实现原样复用作者节点源码（--src 可改路径），不重写数学：
    ~/models/h3-loras/upscaler/latent_upscaler/2d_conv_v1_src/minimax_h3_latent_upscaler_2d.py
权重默认：
    ~/models/h3-loras/upscaler/latent_upscaler/minimax_h3_latent_upscaler_2d_conv_v1_bf16.safetensors

三条规矩：header 重打包（52 字节头里的 v_h/v_w 是引擎读张量的依据，网格不符直接
报错）、双重逐通道归一化（dump 已是 host 归一化，节点工作点在其之上再 (x-mean)/std）、
音频段原样搬运（二采 --audio-frozen）。整段一次前向（不分块）。

跑法（torch venv，清 PYTHONPATH；依赖 torch/safetensors/einops）：
    env -u PYTHONPATH ~/mlxgen-venv/bin/python tools/latent_lift_2d.py \
        draft.bin -o lifted.bin [--height H/16 --width W/16] [--sharpness 1..6]
"""
import argparse
import importlib.util
import os
import struct
import sys
import time
import types

import numpy as np
import torch
from safetensors.torch import load_file

MAGIC = 0x4E493348  # "H3IN"
HEADER = 52
HOME = os.path.expanduser("~")
WEIGHTS = os.path.join(HOME, "models/h3-loras/upscaler/latent_upscaler",
                       "minimax_h3_latent_upscaler_2d_conv_v1_bf16.safetensors")
SRC = os.path.join(HOME, "models/h3-loras/upscaler/latent_upscaler/2d_conv_v1_src",
                   "minimax_h3_latent_upscaler_2d.py")

# Ref2VA/video_vae/config.json 的 24 通道 latents_mean / latents_std。
LATENTS_MEAN = np.array([
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
    -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
    -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
    -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
    -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264],
    np.float32)
LATENTS_STD = np.array([
    1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
    1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
    0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
    0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
    2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
    3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523],
    np.float32)


def read_dump(path):
    data = open(path, "rb").read()
    magic, version = struct.unpack_from("<II", data, 0)
    if magic != MAGIC or version != 1:
        raise SystemExit(f"{path}: 不是 h3.c 的 latent 落盘（magic={magic:08x}）")
    vc, vt, vh, vw, ac, astreams, at = struct.unpack_from("<7i", data, 8)
    nv, na = vc * vt * vh * vw, ac * astreams * at
    if len(data) < HEADER + (nv + na) * 4:
        raise SystemExit(f"{path}: 数据被截断")
    video = np.frombuffer(data, "<f4", nv, HEADER).reshape(vc, vt, vh, vw).copy()
    audio = np.frombuffer(data, "<f4", na, HEADER + nv * 4).reshape(ac, astreams, at).copy()
    return data[:HEADER], video, audio


def write_dump(path, header, video, audio):
    vc, vt, vh, vw = video.shape
    ac, astreams, at = audio.shape
    out = bytearray(header)
    struct.pack_into("<7i", out, 8, vc, vt, vh, vw, ac, astreams, at)
    tmp = path + ".tmp"
    with open(tmp, "wb") as stream:
        stream.write(bytes(out))
        stream.write(np.ascontiguousarray(video, "<f4").tobytes())
        stream.write(np.ascontiguousarray(audio, "<f4").tobytes())
    os.replace(tmp, path)


def bilinear(z, height, width):
    """引擎 h3_latent_io.c 的那套：半像素中心、边缘夹紧、平面 = C×T。仅作参照统计。"""
    ch, frames, h, w = z.shape
    y = np.empty((ch, frames, height, width), np.float32)
    for r in range(height):
        fy = (r + 0.5) * h / height - 0.5
        y0 = min(max(int(np.floor(fy)), 0), h - 1)
        y1 = min(y0 + 1, h - 1)
        dy = fy - y0
        for c in range(width):
            fx = (c + 0.5) * w / width - 0.5
            x0 = min(max(int(np.floor(fx)), 0), w - 1)
            x1 = min(x0 + 1, w - 1)
            dx = fx - x0
            y[:, :, r, c] = ((z[:, :, y0, x0] * (1 - dy) * (1 - dx)
                              + z[:, :, y1, x0] * dy * (1 - dx)
                              + z[:, :, y0, x1] * (1 - dy) * dx
                              + z[:, :, y1, x1] * dy * dx))
    return y


def hf(t):
    out = []
    for c in range(t.shape[0]):
        for i in range(t.shape[1]):
            p = t[c, i]
            lap = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
                   + p[:-2, :-2] + p[2:, 2:] + p[:-2, 2:] + p[2:, :-2]
                   - 8.0 * p[1:-1, 1:-1])
            out.append(lap.var())
    return float(np.mean(out))


def load_author_module(src):
    # 作者节点 import folder_paths（ComfyUI 专有）；只 stub 掉 import 期的
    # 目录注册，加载/前向走我们自己的路径，不碰它的 load_model/scan_models。
    stub = types.ModuleType("folder_paths")
    stub.folder_names_and_paths = {}
    stub.models_dir = "/tmp"
    stub.add_model_folder_path = lambda *a, **k: None
    sys.modules["folder_paths"] = stub
    spec = importlib.util.spec_from_file_location("h3_upscaler_2d_author", src)
    module = importlib.util.module_from_spec(spec)
    sys.modules["h3_upscaler_2d_author"] = module
    spec.loader.exec_module(module)
    return module


def build_model(author, weights, device, precision):
    sd = author._extract_upscaler_sd(author._load_raw_sd(weights))
    cfg = author._detect_arch(sd)
    model = author.VideoLatentResizer(
        in_channels=cfg["in_channels"], in_blocks=cfg["in_blocks"],
        out_blocks=cfg["out_blocks"], channels=cfg["channels"],
        dropout=cfg["dropout"], attn=False, temporal_every=cfg["temporal_every"],
        use_multiscale_temporal=cfg["use_multiscale_temporal"],
        temporal_kernel_sizes=cfg["temporal_kernel_sizes"],
        temporal_kernel=cfg["temporal_kernel"],
        use_dual_scale=cfg["use_dual_scale"], use_coord=cfg["use_coord"],
        use_se=cfg["use_se"], se_reduction=cfg["se_reduction"],
        use_large_kernel=cfg["use_large_kernel"],
        large_kernel_size=cfg["large_kernel_size"],
        large_kernel_every=cfg["large_kernel_every"],
        use_post_refine=cfg["use_post_refine"],
        post_refine_layers=cfg["post_refine_layers"],
        dual_embed_freq=cfg["dual_embed_freq"], embed_dim=cfg["embed_dim"],
        tier_dim=cfg["tier_dim"], learned_upsample_ks=cfg["learned_upsample_ks"])
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        raise SystemExit(f"权重缺 {len(missing)} 键（会静默随机初始化）：{missing[:10]}")
    dtype = {"fp32": torch.float32, "fp16": torch.float16,
             "bf16": torch.bfloat16}[precision]
    model = model.to(device=device, dtype=dtype).eval().requires_grad_(False)
    print(f"[lift2d] {len(sd)} 键全部匹配 | "
          f"参数 {sum(p.numel() for p in model.parameters()):,} | "
          f"tier_dim={cfg['tier_dim']} learned_ps={cfg['learned_upsample_ks']} | "
          f"{precision} @ {device}")
    return model, cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="一采 --dump-latent 产出的 .bin")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--height", type=int, help="目标 latent 高（不给＝精确 2×）")
    ap.add_argument("--width", type=int, help="目标 latent 宽")
    ap.add_argument("--sharpness", type=int, default=1,
                    help="锐度档位 1–6（1=最贴近参考；仅带 tier 通道的权重生效）")
    ap.add_argument("--no-normalize", action="store_true",
                    help="跳过节点的逐通道 mean/std 包装（调试用，正常别开）")
    ap.add_argument("--weights", default=WEIGHTS)
    ap.add_argument("--src", default=SRC, help="作者 2D 节点源码路径")
    ap.add_argument("--precision", default="bf16", choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()

    if (args.height is None) != (args.width is None):
        raise SystemExit("--height 与 --width 要么都不给（精确 2×），要么一起给")
    if not 1 <= args.sharpness <= 6:
        raise SystemExit("--sharpness 必须在 1–6")
    for label, path in (("权重", args.weights), ("作者 2D 节点源码", args.src)):
        if not os.path.isfile(path):
            raise SystemExit(f"找不到{label}：{path}")

    author = load_author_module(args.src)

    torch.set_grad_enabled(False)
    device = torch.device(args.device if args.device != "mps"
                          else ("mps" if torch.backends.mps.is_available() else "cpu"))
    header, video, audio = read_dump(args.input)
    ch, frames, h, w = video.shape
    if ch != 24:
        raise SystemExit(f"latent 通道数 {ch} != 24")
    height = args.height or h * 2
    width = args.width or w * 2
    if height < h or width < w:
        raise SystemExit("2D 放大器只支持放大（目标网格不得小于源）")
    scale = (width / w + height / h) / 2.0

    model, cfg = build_model(author, args.weights, device, args.precision)
    tier = args.sharpness if cfg["tier_dim"] > 0 else None
    if cfg["tier_dim"] == 0 and args.sharpness != 1:
        print("[lift2d] 警告：该权重无 tier 通道，--sharpness 无效，按 1 处理")

    dtype = {"fp32": torch.float32, "fp16": torch.float16,
             "bf16": torch.bfloat16}[args.precision]
    mean = torch.from_numpy(LATENTS_MEAN).view(1, ch, 1, 1, 1).to(
        device=device, dtype=dtype)
    std = torch.from_numpy(LATENTS_STD).view(1, ch, 1, 1, 1).to(
        device=device, dtype=dtype)
    x = torch.from_numpy(video).unsqueeze(0).to(device=device, dtype=dtype)
    if not args.no_normalize:
        x = (x - mean) / std
    started = time.time()
    out = model(x, scale=scale, target_hw=(height, width),
                enable_chunking=False, tier=tier)
    if not args.no_normalize:
        out = out * std + mean
    out = out[0].float().cpu().numpy().astype(np.float32)
    write_dump(args.output, header, out, audio)

    lift = bilinear(video, height, width)
    dc = float(np.median([abs(out[c].mean() - lift[c].mean()) for c in range(ch)]))
    corr = float(np.mean([np.corrcoef(lift[c].ravel(), out[c].ravel())[0, 1]
                          for c in range(ch)]))
    print(f"latent {ch}x{frames}x{h}x{w} -> {height}x{width}  scale={scale:.4f} "
          f"sharpness={args.sharpness} normalize={not args.no_normalize}  "
          f"前向 {time.time() - started:.1f} s")
    print(f"  双线性参照 std={lift.std():6.3f} HF={hf(lift):7.3f}")
    print(f"  放大器输出 std={out.std():6.3f} HF={hf(out):7.3f} "
          f"corr(对双线性)={corr:.3f} 逐通道 DC 中位={dc:.3f}")
    print(f"-> {args.output}")
    print("下一步：./h3 --init-latent 这里；引擎要求 dump 网格与目标严格相等，"
          f"日志应出现 `{width}x{height} latent`")


if __name__ == "__main__":
    main()