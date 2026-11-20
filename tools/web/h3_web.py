#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""h3.c web console: one page for every knob the engine exposes.

    python3 tools/web/h3_web.py [--port 8631] [--repo .]
    python3 tools/web/h3_web.py --backend serve --serve-port 8718

The page itself lives in h3_console.html next to this file and is read on every
request, so the layout can be edited without restarting the server.

Binds to 127.0.0.1 only. It runs ./h3 as a child process, one job at a time (the
GPU is not shared), and writes nothing inside the repository: logs, output
videos, history and user presets live in ~/.h3-console.

The field list below is the single source of truth. The browser builds its form
from /api/schema, and the server builds argv and env from the same definitions,
so the command line shown on screen is exactly the command line that runs.
"""

import argparse
import hashlib
import json
import mimetypes
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOME = Path.home()
CONSOLE_HOME = Path(os.environ.get("H3_CONSOLE_HOME", str(HOME / ".h3-console")))
MODEL_ROOT = Path(os.environ.get("H3_MODEL_ROOT", str(HOME / "models" / "MiniMax-H3")))
LORA_ROOT = HOME / "models" / "h3-loras"
TAOMATE = HOME / "models" / "TaoMate-H3" / "adapter_model.safetensors"
INT8_CACHE = HOME / "models" / "h3-cache"
PIKA = LORA_ROOT / "pika"
# The regenerate-refiner merge: pika flex + 16 ranks of the Open-H3-Regenerate
# refiner. It is a *refinement pass* adapter - it only earns its keep when the
# tail is seeded from the latent upscaler, so it lives apart from the plain
# turbo adapters.
REGEN = LORA_ROOT / "open_regenerate_2k"
REFINER_MERGE = REGEN / "pika_flex_plus_regenerate_r16.safetensors"
# The only surviving two-pass handoff: the released latent upscaler in its
# node-normalized mode. The engine no longer interpolates a mismatched dump,
# so the console runs this between pass 1 and the tail. Default is the 2D-conv
# release (full 1.1-4x coverage, sharpness tiers); the skill's 3D latent_lift.py
# remains reachable through H3_LIFT_SCRIPT. Override the interpreter when torch
# lives in another python, or the script path for another install.
PROGRESS_RE = re.compile(r"([A-Za-z][A-Za-z /]{2,28}?)\s+(\d+)/(\d+)")
REPO = Path(__file__).resolve().parent.parent.parent
LIFT_SCRIPT = Path(os.environ.get(
    "H3_LIFT_SCRIPT", str(REPO / "tools" / "latent_lift_2d.py")))

# --------------------------------------------------------------------------
# schema: every control the page shows, and how it maps onto the engine
# --------------------------------------------------------------------------


def field(fid, label, kind, tier, default=None, **extra):
    item = {"id": fid, "label": label, "kind": kind, "tier": tier,
            "default": default}
    item.update(extra)
    return item


def core_fields():
    return [
        field("prompt", "提示词", "text", "core", "", multiline=True,
              hint="台词类内容先用 4 步 480p 草稿跑 ASR 核对，再付正式档"),
        field("model_dir", "权重根目录", "text", "core", str(MODEL_ROOT),
              ignored=True,
              hint="含 FL2VA/ 与 Ref2VA/ 的上一层；Ref2VA 只在给了有序参考时才用"),
        field("width", "宽", "int", "core", 864, min=128, max=1920, stepv=16),
        field("height", "高", "int", "core", 480, min=128, max=1344, stepv=16),
        field("render_width", "内部模型宽", "int", "core", None, min=128, max=1920,
              stepv=16, hint="低内高外：只在两者同时给且同比时生效"),
        field("render_height", "内部模型高", "int", "core", None, min=128, max=1344,
              stepv=16),
        field("frames", "帧数", "int", "core", 56, min=22, max=362,
              hint="可用阶梯 5+17n：22 / 39 / 56 / 107 / 124 / 243 / 362"),
        field("seconds", "时长秒", "float", "core", None, min=0.2, max=15.1,
              hint="给了就代替帧数（24fps）"),
        field("steps", "步数", "int", "core", 20, min=1, max=50,
              hint="1 步只在配 --init-latent 时合法"),
        field("seed", "种子", "int", "core", 42, min=0, max=2 ** 31 - 1),
        field("sampler", "求解器", "enum", "core", "euler",
              options=["euler", "ab2", "heun", "renoise"],
              hint="renoise 配 --knots 是官方 Flex 真配方；少步数 ab2 通常更好"),
        field("knots", "显式 sigma 网格", "text", "core", "",
              hint="steps+1 个严格递减、以 0 结尾。Flex 六步："
                   "1000,750,500,250,100,40,0；首值低于 1000 必须配 --init-latent"),
        field("shift", "视频 flow shift", "float", "core", None, min=0.0, max=100.0,
              flag="--shift", hint="默认 12；少步数可试 16"),
        field("audio_shift", "音频 flow shift", "float", "core", None, min=0.0,
              max=100.0, flag="--audio-shift", hint="默认 3"),
        field("vae_bf16", "BF16 解码 VAE", "bool", "core", True, flag="--vae-bf16",
              off_flag="--vae-f32",
              hint="默认开。实测 1344x768/56f：240s → 70s（3.40x），live 9.55 → 4.81 GiB。"
                   "关掉走 F32（bit-identical 参考路径，PSNR≈44dB 差异）"),
        field("oversize", "允许超出 768p 上限", "bool", "core", False,
              flag="--oversize", hint="实测 1920x1088 6 步 17.2 分钟不 OOM，"
                                      "但变大不等于变清晰"),
        field("profile", "分阶段计时", "bool", "core", True, flag="--profile",
              env=[("H3_PROFILE", "1")]),
        field("frames_dir", "逐帧 PPM 输出目录", "text", "core", "",
              flag="--frames-dir", hint="留空只出 mp4"),
        field("output", "输出文件名", "text", "core", "",
              hint="留空 = ~/.h3-console/out/h3-<时间戳>.mp4"),
    ]


def media_fields():
    return [
        field("lora", "LoRA", "path", "media", "", kinds=[".safetensors"],
              root=str(PIKA),
              hint="合并进 BF16 权重；path/size/mtime/scale 都在缓存键里"),
        field("lora_scale", "LoRA 强度", "float", "media", None, min=0.0, max=4.0,
              flag="--lora-scale"),
        field("lora_steps", "LoRA 步数", "int", "media", None, min=-50, max=50,
              flag="--lora-steps", hint="0 跟随卡推荐，负数保持请求步数，正数强制"),
        field("lora_shift", "LoRA shift", "float", "media", None, min=0.0, max=100.0,
              flag="--lora-shift"),
        field("first_frame", "首帧", "path", "media", "", kinds=[".png", ".jpg"],
              hint="FL2VA 首尾帧链路"),
        field("last_frame", "尾帧", "path", "media", "", kinds=[".png", ".jpg"]),
        field("ref_images", "参考图（Ref2VA，有序）", "paths", "media", [],
              kinds=[".png", ".jpg"], flag="--ref-image",
              hint="面积 ≤414720px（如 864x480）时跨画布不变，可安全携带 conditioning"),
        field("ref_image_size", "参考图尺寸策略", "enum", "media", None,
              options=["match", "max"], flag="--ref-image-size"),
        field("ref_strength", "参考强度 Ref2VA", "float", "media", 1.0,
              min=0.0, max=2.0, step=0.05, flag="--ref-strength",
              hint="缩放参考 token 在注意力中的 value（ComfyUI reference_strength）："
                   "1.0 原样，0 忽略外观，2 加倍"),
        field("cond_aug", "条件确定性", "float", "media", 0.999,
              min=0.0, max=1.0, step=0.001, flag="--cond-aug",
              hint="ComfyUI visual_cond_noise_aug：条件 latent 掺噪 aug*latent+(1-aug)*noise，"
                   "条件 timestep 钉在 aug。0.999 默认（0.1% 噪声），1.0 完全确定，0 完全不确定"),
        field("ref_videos", "参考视频（含内嵌音频）", "paths", "media", [],
              kinds=[".mp4", ".mov"], flag="--ref-video"),
        field("ref_silent_videos", "参考视频（静音）", "paths", "media", [],
              kinds=[".mp4", ".mov"], flag="--ref-silent-video"),
        field("ref_audio", "独立参考音频", "path", "media", "",
              kinds=[".wav", ".mp3"]),
    ]


def speed_fields():
    return [
        field("reuse", "去噪器复用", "enum", "speed", None, options=[1, 2, 3],
              flag="--reuse", hint="1 精确 / 2 快 / 3 激进"),
        field("layers", "DiT 层数", "enum", "speed", None, options=[50, 45, 40],
              flag="--layers"),
        field("core_reuse", "core 刷新", "enum", "speed", None, options=[1, 4, 6],
              flag="--core-reuse"),
        field("token_reduction", "注意力内减 token", "bool", "speed", False,
              flag="--token-reduction",
              hint="实测 480p/8步 attention 工作 -35%（广播）/ -21%（仅 K/V），"
                   "720p -29% / -20%，细节保住。默认关"),
        field("tr_mode", "token 缩减模式", "enum", "speed", None,
              options=["full", "attention"],
              env_only="H3_TOKEN_REDUCTION_ATTENTION_ONLY",
              env_value={"attention": "1", "full": "0"}),
        field("tr_blocks", "token 缩减层窗口", "text", "speed", "",
              env_only="H3_TOKEN_REDUCTION_BLOCKS", hint="BEGIN:END"),
        field("tr_early", "前期不缩减", "text", "speed", "",
              env_only="H3_TOKEN_REDUCTION_EARLY", hint="0 或 STEPS:END"),
        field("tr_scale", "池化强度", "float", "speed", None, min=0.0, max=2.0,
              env_only="H3_TOKEN_REDUCTION_SCALE"),
        field("int8_row_fc2", "单尺度 int8 FC2", "bool", "speed", False,
              flag="--use-int8-row-fc2", hint="M5 更快，数值更激进（实测 4.1%）"),
        field("ssd_streaming", "SSD 流式 BF16 层", "bool", "speed", False,
              flag="--ssd-streaming"),
        field("command_blocks", "每命令块 DiT 块数", "int", "speed", None,
              min=1, max=50, env_only="H3_DIT_COMMAND_BLOCKS",
              hint="M5 默认 8 最快；4/12/16/逐块均逐位一致"),
        field("int8_cache", "int8 权重缓存目录", "text", "speed", "",
              env_only="H3_INT8_CACHE",
              hint="留空=不启用。实测逐位一致；本机 72 GiB 已建，载入 90s→56s。"
                   "设了目录就默认自动落盘（见下一项），新 LoRA/网格首跑建缓存、之后命中"),
        field("int8_cache_write", "缓存 miss 时自动落盘", "enum", "speed", "1",
              options=["1", "0"], env_only="H3_INT8_CACHE_WRITE",
              hint="默认开：设了缓存目录就把新变体（int8 权重 ~18 GiB/LoRA ＋ AdaLN "
                   "~135 MB/网格）写进去，下次命中省掉量化＋AdaLN 投影（实测约 22 s/趟，"
                   "逐位一致）。设 0 = 只读不写，回到引擎的保守默认"),
        field("cond_cache", "conditioning 缓存目录", "text", "speed", "",
              env_only="H3_COND_CACHE",
              hint="始终读写，留空=用默认 ~/.cache/h3；实测逐位一致，最多 20 条，"
                   "超出按写入时间淘汰最旧的。普通运行的键含画布/参考文件/首尾帧；"
                   "一采二采（给了 dump/init latent）只按 提示词+帧数+参考图尺寸 命中"),
    ]


def twopass_fields():
    return [
        field("dump_latent", "一采落盘路径", "text", "twopass", "",
              flag="--dump-latent", hint="给了一采就存 joint latent，供二采吃"),
        field("init_latent", "二采输入 latent", "text", "twopass", "",
              flag="--init-latent",
              hint="二采强制命中 conditioning 缓存并继承一采的参考图/首尾帧；"
                   "未命中直接报错（H3_COND_REQUIRE_HIT=0 可放行）"),
        field("cond_relax", "二采允许重算 conditioning", "bool", "twopass", False,
              ignored=True, env=[("H3_COND_REQUIRE_HIT", "0")],
              hint="默认不勾：命中不上一律失败，避免悄悄换一份文本实现。"
                   "勾选=未命中时只警告并重新编码，A/B 不再可比"),
        field("audio_frozen", "音频冻结", "bool", "twopass", False,
              flag="--audio-frozen", env=[("H3_AUDIO_FROZEN", "1")],
              hint="二采（填了二采输入 latent）默认冻结，无需勾选；"
                   "勾选只是显式强制。要让二采重新去噪音频，在附加参数写 "
                   "--audio-unfrozen"),
    ]


SLOWER_FLAGS = [
    ("--use-slower-bf16-mlp", "回退 MLP 到 BF16/MPS"),
    ("--use-slower-bf16-qkv", "回退 QKV 到 BF16"),
    ("--use-slower-bf16-attention-output", "回退注意力输出"),
    ("--use-slower-row-major-attention-output", "恢复 SDPA 转置"),
    ("--use-slower-unfused-int8-inputs", "拆分量化核"),
    ("--use-slower-unfused-qkv-rope", "拆分 Q/K norm+RoPE"),
    ("--use-slower-scalar-qkv-rms", "标量 Q/K RMS 载入"),
    ("--use-slower-uncached-int8-scales", "重读投影尺度"),
    ("--use-slower-dynamic-fc1-k", "FC1 运行时 K 环"),
    ("--use-slower-grouped-quantizer", "256 线程 FC2 量化器"),
    ("--use-reference-rope", "关闭 256 RoPE 适配"),
]

DISABLE_FLAGS = [
    "H3_DISABLE_INT8_MLP", "H3_DISABLE_INT8_QKV", "H3_DISABLE_INT8_ATTENTION_OUT",
    "H3_DISABLE_FUSED_MLP", "H3_DISABLE_FUSED_PATCH_PACK",
    "H3_DISABLE_FUSED_PATCH_CAST", "H3_DISABLE_FUSED_FINAL_HEAD",
    "H3_DISABLE_FUSED_FINAL_SLICE", "H3_DISABLE_FUSED_GATE_ADALN",
    "H3_DISABLE_FUSED_TOKEN_ADALN", "H3_DISABLE_FUSED_TOKEN_POOL_ADALN",
    "H3_DISABLE_FUSED_CROSS_BLOCK_ADALN", "H3_DISABLE_FUSED_INT8_MLP_INPUT",
    "H3_DISABLE_FUSED_INT8_QKV_INPUT", "H3_DISABLE_FUSED_INT8_QKV_ROPE",
    "H3_DISABLE_HEAD_MAJOR_ATTENTION_OUTPUT", "H3_DISABLE_HEAD_MAJOR_SDPA",
    "H3_DISABLE_EXACT_SIMD_GATE_ADALN", "H3_DISABLE_VECTOR_GATE_ADALN",
    "H3_DISABLE_VECTOR_QKV_RMS", "H3_DISABLE_VECTOR_QKV_ROPE",
    "H3_DISABLE_NAX_LINEAR", "H3_DISABLE_NAX_MLP", "H3_DISABLE_NAX_MORTON",
    "H3_DISABLE_DIT_ACTIVATION_ALIAS", "H3_DISABLE_CACHED_QKV",
    "H3_DISABLE_COOP_QKV", "H3_DISABLE_GRAPH_DATA_CACHE",
    "H3_DISABLE_QKV_FULL_K", "H3_DISABLE_FC1_FULL_K",
    "H3_DISABLE_QKV_LOCAL_SCALES", "H3_DISABLE_INT8_LOCAL_SCALES",
    "H3_DISABLE_INT8_LINEAR_KNOWN", "H3_DISABLE_TOKEN_REDUCTION",
]


def advanced_fields():
    return [
        field("vae_compute_mode", "VAE 计算模式", "enum", "adv", None,
              options=["f32", "bf16"], env_only="H3_VAE_COMPUTE_MODE"),
        field("vae_weight_mode", "VAE 权重筛查", "enum", "adv", None,
              options=["f32", "bf16", "int8"], env_only="H3_VAE_WEIGHT_MODE",
              hint="筛查用；int8 实测无收益"),
        field("vae_tile_pixels", "VAE tile 边长", "int", "adv", None, min=16,
              max=4096, stepv=16, env_only="H3_VAE_TILE_PIXELS",
              hint="默认读声明值 256。偏离声明值会暴露 tile 接缝网格："
                   "320 是信号的 4.2%，512 是 13.2%，1536 是 21.6%"),
        field("vae_spec_tiling", "声明 tiling", "enum", "adv", None,
              options=["1", "0"], env_only="H3_VAE_SPEC_TILING",
              hint="0 = 回退代价规划器（768p 会选 320，接缝闪烁 +1.13σ）"),
        field("vae_pipeline", "VAE 流水", "enum", "adv", None, options=["1", "0"],
              env_only="H3_VAE_PIPELINE",
              hint="0 走串行路径，读 encode/wait 分解时用它"),
        field("ab2_clamp", "AB2 clamp", "enum", "adv", None, options=["1", "0"],
              env_only="H3_AB2_CLAMP"),
        field("step_cache", "step cache 阈值", "float", "adv", None, min=0.0,
              max=1.0, env_only="H3_STEP_CACHE", hint="实测被 AB2 支配，默认别开"),
        field("skip_cache", "PAB 广播阈值", "float", "adv", None, min=0.0, max=1.0,
              env_only="H3_SKIP_CACHE"),
        field("attn_bcast", "注意力广播", "enum", "adv", None, options=["1", "0"],
              env_only="H3_ATTN_BCAST"),
        field("gpu_sampler", "强制 GPU 采样器", "enum", "adv", None,
              options=["1", "0"], env_only="H3_GPU_SAMPLER"),
        field("cpu_sampler", "强制 CPU 采样器", "enum", "adv", None,
              options=["1", "0"], env_only="H3_CPU_SAMPLER"),
        field("canvas_limit", "画布上限（像素）", "int", "adv", None, min=100000,
              max=40000000, env_only="H3_CANVAS_LIMIT",
              hint="默认 768*1344；--oversize 时 4x"),
        field("extra_args", "附加原始参数", "text", "adv", "", raw=True,
              hint="按空白切分，只接受 --已知长选项 与数字"),
        field("extra_env", "附加 H3_* 环境变量", "envlines", "adv", "",
              env_lines=True,
              hint="一行一个 NAME=value，覆盖上面的控件。用来碰没做成控件的探针，"
                   "例如 H3_NAX=1、H3_QWEN_PREFETCH_DEPTH=3、H3_DEBUG_GPU_MEMORY=1"),
        field("disable", "关闭某内核路径（诊断用）", "multiselect", "adv", [],
              options=DISABLE_FLAGS, env_multi=True),
    ] + [field("flag_" + flag.lstrip("-").replace("-", "_"), label, "bool",
               "adv", False, flag=flag) for flag, label in SLOWER_FLAGS]


GROUP_OF = {
    "prompt": "脚本与权重", "model_dir": "脚本与权重",
    "width": "画布", "height": "画布", "render_width": "画布",
    "render_height": "画布", "oversize": "画布",
    "frames": "时长", "seconds": "时长",
    "steps": "采样", "seed": "采样",
    "sampler": "求解器与 sigma 网格", "knots": "求解器与 sigma 网格",
    "shift": "求解器与 sigma 网格", "audio_shift": "求解器与 sigma 网格",
    "vae_bf16": "VAE 与诊断", "profile": "VAE 与诊断",
    "frames_dir": "VAE 与诊断", "output": "VAE 与诊断",
    "lora": "LoRA", "lora_scale": "LoRA", "lora_steps": "LoRA",
    "lora_shift": "LoRA",
    "first_frame": "首尾帧（FL2VA）", "last_frame": "首尾帧（FL2VA）",
    "ref_images": "有序参考（Ref2VA）", "ref_image_size": "有序参考（Ref2VA）",
    "ref_videos": "有序参考（Ref2VA）", "ref_silent_videos": "有序参考（Ref2VA）",
    "ref_audio": "有序参考（Ref2VA）",
    "reuse": "复用与层数", "layers": "复用与层数", "core_reuse": "复用与层数",
    "token_reduction": "token 缩减", "tr_mode": "token 缩减",
    "tr_blocks": "token 缩减", "tr_early": "token 缩减", "tr_scale": "token 缩减",
    "int8_row_fc2": "内核选择", "ssd_streaming": "内核选择",
    "command_blocks": "内核选择",
    "int8_cache": "磁盘缓存", "cond_cache": "磁盘缓存",
    "dump_latent": "一采 / 二采", "init_latent": "一采 / 二采",
    "cond_relax": "一采 / 二采",
    "audio_frozen": "一采 / 二采",
    "vae_compute_mode": "VAE 底层", "vae_weight_mode": "VAE 底层",
    "vae_tile_pixels": "VAE 底层", "vae_spec_tiling": "VAE 底层",
    "vae_pipeline": "VAE 底层",
    "ab2_clamp": "采样器实验", "step_cache": "采样器实验",
    "skip_cache": "采样器实验", "attn_bcast": "采样器实验",
    "gpu_sampler": "采样器实验", "cpu_sampler": "采样器实验",
    "canvas_limit": "画布上限",
    "extra_args": "原始输入", "extra_env": "原始输入",
    "disable": "逐个关闭内核（诊断）",
}

# Measured values only: the frame ladder the decoder chunks on, and the sigma
# grids that were actually verified against the released adapters.
CHIPS = {
    "frames": [22, 39, 56, 107, 124, 243, 362],
    "knots": [
        {"label": "Flex 六步", "value": "1000,750,500,250,100,40,0", "steps": 6},
        {"label": "一采四步", "value": "1000,875,750,625,500", "steps": 4},
        {"label": "二采尾两步", "value": "500,125,0", "steps": 2},
        {"label": "二采尾一步（对照档，非默认）", "value": "500,0", "steps": 1},
    ],
}

CANVAS_CHIPS = [
    {"label": "512²（锚点）", "width": 512, "height": 512},
    {"label": "864×480（480p）", "width": 864, "height": 480},
    {"label": "1344×768（768p 上限）", "width": 1344, "height": 768},
    {"label": "1920×1088（oversize：变大不变清）", "width": 1920, "height": 1088,
     "set": {"oversize": True}},
]

SCHEMA = core_fields() + media_fields() + speed_fields() + twopass_fields() \
    + advanced_fields()
# Resolve every argv flag once, so the browser's history loader and the server's
# builder agree on --width vs --render-width without duplicating the naming rule.
for _item in SCHEMA:
    if _item.get("env_only") or _item.get("env_multi") or _item.get("env_lines") \
            or _item.get("raw") or _item.get("ignored") or \
            _item["id"] in ("prompt", "output"):
        continue
    _item.setdefault("flag", "--" + _item["id"].replace("_", "-"))
del _item
FIELDS = dict((item["id"], item) for item in SCHEMA)
for _item in SCHEMA:
    _item["group"] = GROUP_OF.get(_item["id"],
                                  "强制回退" if _item["id"].startswith("flag_")
                                  else "其他")
del _item
BY_FLAG = dict((item["flag"], item) for item in SCHEMA if "flag" in item)
BY_ENV = dict((item["env_only"], item) for item in SCHEMA if item.get("env_only"))

TIERS = [("core", "常用"), ("media", "参考与 LoRA"), ("speed", "提速"),
         ("twopass", "两趟采样"), ("adv", "专家 / 内核开关")]

# --------------------------------------------------------------------------
# presets: recipes measured on this engine
# --------------------------------------------------------------------------

FOX = ("A red fox walks through fresh snow in a pine forest. Medium tracking "
       "shot, natural winter light, realistic fur, soft footsteps and wind.")


def preset_prompt(relative):
    """Pull a project prompt out of the repo so presets stay in sync with the
    shot files instead of copying their text."""
    try:
        return (REPO / relative).read_text(errors="replace").strip()
    except OSError:
        return ""


S17 = preset_prompt("outputs/hare_tortoise/prompts/S17.txt")

PRESETS = [
    {"name": "锚点回归 512²/22f/4步", "expect_md5":
        "2047c792433a29fdc3b424c26e4d53fe",
     "note": "README 里的规范指纹，改完代码先跑它（84 s）",
     "values": {"prompt": FOX, "width": 512, "height": 512, "frames": 22,
                "steps": 4, "seed": 42, "sampler": "euler", "profile": True}},
    {"name": "Pika Flex 六步 768p 正式", "expect_md5": None,
     "note": "官方 6 步卡：--knots + renoise 才是真配方；11.2 分钟",
     "values": {"prompt": FOX, "width": 1344, "height": 768, "frames": 56, "steps": 6,
                "sampler": "renoise", "knots": "1000,750,500,250,100,40,0",
                "lora": str(PIKA / "pika_h3_flex_fl2va_comfy_bf16.safetensors"),
                "vae_bf16": True, "int8_cache": str(INT8_CACHE), "profile": True}},
    {"name": "低成本审片 4步 480p", "expect_md5": None,
     "note": "约 3.0 分钟看构图、听台词，选中稿再付 768p 尾；顺带把 conditioning 写入缓存。"
             "这是控制台的 4 步草稿档（Flex 权重 ＋ renoise 四点网格），与命令行交付档 "
             "tools/h3render.py 的 film480（turbo lite ／ shift 6）不是同一配方，别互抄参数",
     "values": {"prompt": S17, "width": 864, "height": 480, "frames": 56, "steps": 4,
                "sampler": "renoise", "knots": "1000,875,750,625,500",
                "lora": str(PIKA / "pika_h3_flex_fl2va_comfy_bf16.safetensors"),
                "vae_bf16": True, "int8_cache": str(INT8_CACHE),
                "dump_latent": str(CONSOLE_HOME / "latent" / "pass1.bin"),
                "cond_cache": str(CONSOLE_HOME / "cond"), "profile": True}},
    {"name": "二采尾 · node lift＋refiner＋2步＋减token @768p", "expect_md5": None,
     "note": "二采唯一配方，出处是 skill h3-longtake-chaining 的「默认配方」，本预设只是它的一个实例："
             "node lift（官方 latent 放大器，header 重打包成目标尺寸）＋ pika+refiner 合并件 "
             "＋ 2 尾步 ＋ --token-reduction，四件缺一不可。"
             "init-latent 必须指向放大器产物；引擎不再插值 latent，尺寸不符直接报错。"
             "吃 864×480 草稿时要显式给目标 latent 尺寸："
             "`python3 tools/latent_lift_2d.py "
             "latent/pass1.bin -o latent/pass1.lifted.bin --height 48 --width 84`；"
             "草稿用 672×384 时不给尺寸即精确 2×；网页的「一采 → node lift → 二采尾」"
             "会自动按目标画布算这两个数。"
             "refiner 合并件只属精修档，拿去跑全步数会换镜头。"
             "缓存目录必须和一采一致，否则引擎直接报错",
    "values": {"prompt": S17, "width": 1344, "height": 768, "frames": 56, "steps": 2,
               "sampler": "euler", "knots": "500,125,0",
               "token_reduction": True,
                "lora": str(REFINER_MERGE),
                "init_latent": str(CONSOLE_HOME / "latent" / "pass1.lifted.bin"),
                "vae_bf16": True, "int8_cache": str(INT8_CACHE),
                "cond_cache": str(CONSOLE_HOME / "cond"),
                "profile": True}},
    {"name": "TaoMate 三步 480p", "expect_md5": None,
     "note": "T2AV 3 步卡，480p×56f 约 2m16s；scale 0.6 更稳",
     "values": {"prompt": FOX, "width": 864, "height": 480, "frames": 56, "steps": 3,
                "sampler": "euler", "lora": str(TAOMATE),
                "vae_bf16": True, "profile": True}},
]

# --------------------------------------------------------------------------
# argv / env building
# --------------------------------------------------------------------------

RAW_FLAG = re.compile(r"^--[a-z][a-z0-9]*(-[a-z0-9]+)*$"
                      r"|^--[a-z][a-z0-9]*(-[a-z0-9]+)*=[0-9.]+$")
RAW_NUMBER = re.compile(r"^-?[0-9]*\.?[0-9]+$")


class BuildError(Exception):
    pass


def _num(value, item):
    try:
        return float(value) if item["kind"] == "float" else int(value)
    except (TypeError, ValueError):
        raise BuildError("%s 需要数字（收到 %r）" % (item["label"], value))
    except OverflowError:
        raise BuildError("%s 超出范围" % item["label"])


def _check(number, item):
    if item.get("min") is not None and number < item["min"]:
        raise BuildError("%s 小于下限 %s" % (item["label"], item["min"]))
    if item.get("max") is not None and number > item["max"]:
        raise BuildError("%s 超过上限 %s" % (item["label"], item["max"]))
    return number


def validate_grid(values):
    """Catch the schedule mistakes before the 40-90 s weight load, not after."""
    knots = str(values.get("knots") or "").strip()
    steps = values.get("steps")
    steps = int(steps) if steps not in (None, "") else 20
    has_dump = bool(str(values.get("init_latent") or "").strip())
    if steps == 1 and not has_dump:
        raise BuildError("--steps 1 只在二采合法（配 init_latent）；从纯噪声一步"
                         "只能得到均值")
    if not knots:
        return
    try:
        grid = [float(part) for part in re.split(r"[,\s]+", knots) if part]
    except ValueError:
        raise BuildError("sigma 网格里有非数字：%s" % knots)
    if len(grid) < 2:
        raise BuildError("sigma 网格至少两个值")
    if grid[-1] != 0.0 and not str(values.get("dump_latent") or "").strip():
        raise BuildError("网格止于 %g 会在半途停下：正式出片请以 0 结尾，"
                         "一采半途停要配一采落盘路径" % grid[-1])
    if any(a <= b for a, b in zip(grid, grid[1:])):
        raise BuildError("sigma 网格必须严格递减：%s" % knots)
    if len(grid) != steps + 1:
        raise BuildError("sigma 网格要 steps+1 个值：当前 %d 个值配 %d 步；"
                         "按网格设成 %d 步或改网格"
                         % (len(grid), steps, len(grid) - 1))
    if grid[0] < 1000.0 and not has_dump:
        raise BuildError("首值 %g 低于 1000 必须配二采输入 latent，否则等于"
                         "要求模型从非纯噪声起步却没有给种子样本" % grid[0])


def build(values):
    """Map the form onto argv plus env, emitting only what the operator set."""
    argv = []
    env = {}
    prompt = (values.get("prompt") or "").strip()
    if not prompt:
        raise BuildError("提示词不能为空")
    wanted_dir = str(values.get("model_dir") or MODEL_ROOT).strip()
    if safe_path(wanted_dir) is None:
        raise BuildError("权重根目录不在允许范围内：%s" % wanted_dir)
    validate_grid(values)
    argv += ["-p", prompt]
    for item in SCHEMA:
        fid, kind = item["id"], item["kind"]
        if fid in ("prompt", "output") or item.get("ignored") or \
                item.get("env_only") or item.get("env_multi") or \
                item.get("env_lines") or item.get("raw"):
            continue
        value = values.get(fid, item["default"])
        flag = item.get("flag", "--" + fid.replace("_", "-"))
        if kind == "bool":
            if value:
                argv.append(flag)
            elif item.get("off_flag"):
                argv.append(item["off_flag"])
        elif kind in ("int", "float"):
            if value not in (None, ""):
                number = _check(_num(value, item), item)
                argv += [flag, str(int(number)) if kind == "int" else "%g" % number]
        elif kind == "enum":
            if value not in (None, ""):
                argv += [flag, str(value)]
        elif kind == "text":
            if value:
                value = str(value).strip()
                if fid in ("dump_latent", "init_latent", "frames_dir") and \
                        safe_path(value) is None:
                    raise BuildError("%s 指向允许目录之外（仓库、~/models、"
                                     "~/.h3-console、桌面、下载、 Movies）：%s"
                                     % (item["label"], value))
                if fid == "init_latent" and not Path(value).exists():
                    raise BuildError("二采输入 latent 还不存在：%s（先跑一采并填"
                                     "一采落盘路径）" % value)
                argv += [flag, value]
        elif kind == "path":
            if value:
                require_readable(str(Path(value).expanduser()), item)
                argv += [flag, str(Path(value).expanduser())]
        elif kind == "paths":
            for path in value or []:
                require_readable(str(Path(path).expanduser()), item)
                argv += [flag, str(Path(path).expanduser())]
    for item in SCHEMA:
        if not item.get("env_only"):
            continue
        value = values.get(item["id"], item["default"])
        if value in (None, "", False):
            continue
        if item.get("env_value"):
            value = item["env_value"].get(str(value), value)
        elif item["kind"] == "int":
            value = str(int(_check(_num(value, item), item)))
        elif item["kind"] == "float":
            value = "%g" % _check(_num(value, item), item)
        env[item["env_only"]] = str(value)
    for name in values.get("disable", []) or []:
        if str(name) in DISABLE_FLAGS:
            env[str(name)] = "1"
    for item in SCHEMA:
        if item.get("env") and values.get(item["id"]):
            for name, value in item["env"]:
                env[name] = value
    for line in (values.get("extra_env") or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, separator, value = line.partition("=")
        name = name.strip()
        if not separator or not re.match(r"^H3_[A-Z0-9_]{2,}$", name):
            raise BuildError("附加环境变量要写成 H3_NAME=value：%s" % line)
        env[name] = value.strip()
    for token in (values.get("extra_args") or "").split():
        if token.startswith("-"):
            if not RAW_FLAG.match(token.split("=", 1)[0]):
                raise BuildError("原始参数里不允许 %s" % token)
        elif not RAW_NUMBER.match(token):
            raise BuildError("原始参数里不允许 %s" % token)
        argv.append(token)
    return argv, env


def require_readable(path, item):
    resolved = safe_path(path)
    if resolved is None or not resolved.exists():
        raise BuildError("%s 指向不可读路径（只允许仓库、~/models、~/.h3-console 等）："
                         "%s" % (item["label"], path))


def command_text(binary, model_dir, output, argv, env):
    prefix = "".join("%s=%s " % (key, _quote(value))
                     for key, value in sorted(env.items()))
    parts = [str(binary), "-d", str(model_dir)] + argv + ["-o", str(output)]
    return prefix + " ".join(_quote(part) for part in parts)


def _quote(text):
    text = str(text)
    if re.match(r"^[A-Za-z0-9_./:@+=,-]+$", text):
        return text
    return "'" + text.replace("'", "'\\''") + "'"


# --------------------------------------------------------------------------
# job runner: one job at a time, the GPU is not shared
# --------------------------------------------------------------------------


class Job(object):
    def __init__(self, jid, argv, env, output, preset, model_dir):
        self.id = jid
        self.argv = argv
        self.env = env
        self.output = Path(output)
        self.preset = preset
        self.model_dir = model_dir
        self.started = time.time()
        self.ended = None
        self.rc = None
        self.process = None
        self.log_path = CONSOLE_HOME / "logs" / ("job-%s.log" % jid)
        self.tail = ""
        self.phases = {}
        self.notes = []
        self.dump = None

    def snapshot(self):
        return {"id": self.id, "running": self.rc is None and self.process is not None,
                "started": self.started, "rc": self.rc, "output": str(self.output),
                "preset": self.preset, "phases": self.phases, "md5": self.md5(),
                "seconds": round((self.ended or time.time()) - self.started, 1),
                "log": self.tail[-7000:], "notes": self.notes[-12:],
                "dump": self.dump, "profile": self.profile_lines(),
                "command": command_text(
                    REPO / "h3", self.model_dir, self.output, self.argv, self.env)}

    def md5(self):
        marker = Path(str(self.output) + ".md5")
        return marker.read_text().strip() if marker.exists() else None

    def profile_lines(self):
        if not self.log_path.exists():
            return []
        keep = []
        for line in self.log_path.read_text(errors="replace").splitlines():
            if re.search(r"(h3: GPU|h3: .*\.?\d+ s|h3: video VAE|h3: LoRA)", line):
                keep.append(line.strip())
        return keep[-40:]


class Runner(object):
    def __init__(self, repo):
        self.repo = Path(repo)
        self.binary = self.repo / "h3"
        self.lock = threading.Lock()
        self.current = None
        self.jobs = []
        (CONSOLE_HOME / "logs").mkdir(parents=True, exist_ok=True)
        (CONSOLE_HOME / "out").mkdir(parents=True, exist_ok=True)

    def active(self):
        return self.current if self.current and self.current.rc is None else None

    def start(self, values, preset):
        with self.lock:
            if self.active():
                raise BuildError("已经有任务在跑，先停掉或等它结束")
            argv, env = build(values)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            wanted = (values.get("output") or "").strip()
            if wanted:
                output = safe_path(wanted) or (CONSOLE_HOME / "out" / wanted)
            else:
                output = CONSOLE_HOME / "out" / ("h3-%s.mp4" % stamp)
            if not str(output).endswith(".mp4"):
                output = Path(str(output) + ".mp4")
            model_dir = safe_path(values.get("model_dir") or "") or MODEL_ROOT
            job = Job(stamp, argv, env, output, preset, model_dir)
            full_env = dict(os.environ)
            full_env.update(job.env)
            full_env.setdefault("H3_FFMPEG", "/opt/homebrew/bin/ffmpeg")
            command = [str(self.binary), "-d", str(model_dir)] + argv + \
                ["-o", str(output)]
            handle = open(str(job.log_path), "wb", buffering=0)
            handle.write(("$ " + command_text(self.binary, model_dir, output,
                                              argv, env) + "\n").encode())
            try:
                job.process = subprocess.Popen(
                    command, cwd=str(self.repo), env=full_env, stdout=handle,
                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                    start_new_session=True)
            except OSError as error:
                handle.close()
                raise BuildError("启动失败：%s" % error)
            self.current = job
            self.jobs.insert(0, job)
            self.jobs = self.jobs[:60]
            threading.Thread(target=self._watch, args=(job, handle),
                             daemon=True).start()
            return job

    def _watch(self, job, handle):
        while job.process.poll() is None:
            self._read_progress(job)
            time.sleep(0.7)
        job.rc = job.process.returncode
        job.ended = time.time()
        handle.close()
        self._read_progress(job)
        if job.output.exists() and job.output.stat().st_size > 0:
            digest = hashlib.md5()
            with open(str(job.output), "rb") as source:
                for block in iter(lambda: source.read(1 << 20), b""):
                    digest.update(block)
            Path(str(job.output) + ".md5").write_text(digest.hexdigest())
        self._append_history(job)

    def _read_progress(self, job):
        try:
            size = job.log_path.stat().st_size
        except OSError:
            return
        with open(str(job.log_path), "rb") as source:
            source.seek(max(0, size - 65536))
            text = source.read().decode("utf-8", "replace")
        job.tail = text
        phases = {}
        for name, done, total in PROGRESS_RE.findall(text.replace("\r", "\n")):
            key = name.strip()
            if 2 < len(key) < 30:
                phases[key] = [int(done), int(total)]
        phases.update({k: v for k, v in job.phases.items() if k.startswith("_")})
        job.phases = phases
        notes = []
        for line in text.splitlines():
            if line.startswith("h3: ") and ("warning" in line or "error" in line
                                            or "seeded from" in line
                                            or "using the declared" in line
                                            or "wrote" in line):
                notes.append(line.strip())
            match = re.search(r"--dump-latent (\S+)", line)
            if match:
                job.dump = match.group(1)
        job.notes = notes

    def stop(self, job):
        if job and job.process and job.rc is None:
            try:
                os.killpg(os.getpgid(job.process.pid), signal.SIGTERM)
            except OSError:
                return False
            return True
        return False

    def get(self, jid):
        for job in self.jobs:
            if job.id == jid:
                return job
        return None

    def _append_history(self, job):
        row = {"id": job.id, "preset": job.preset, "rc": job.rc,
               "seconds": round((job.ended or time.time()) - job.started, 1),
               "output": str(job.output), "md5": job.md5(), "dump": job.dump,
               "argv": job.argv, "env": job.env, "model_dir": str(job.model_dir),
               "profile": job.profile_lines()}
        with open(str(CONSOLE_HOME / "history.jsonl"), "a") as sink:
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")



class ServeRunner(object):
    """Backend that reuses a resident `h3 serve` process.

    The C server already holds the weights in memory and answers a flat JSON
    mirroring the CLI flags. This runner reuses build() for validation and the
    same Job/history plumbing, but posts /v1/generate instead of spawning a
    fresh ./h3 per job. The server is serial, so active() still refuses a
    second job; the win is skipping weight residency between jobs.

    Env-only H3_* knobs that /v1/generate does not understand are rejected
    up front with a clear message rather than silently dropped.
    """
    # Flat JSON keys accepted by h3_serve.c::serve_params. Keep in sync with
    # README "Resident server". Anything else must be an H3_* env the server
    # reads itself (sampler/shift/attn are covered by their flat keys).
    FLAT = {
        "width", "height", "frames", "seconds", "steps", "seed", "reuse",
        "layers", "core-reuse", "draft-steps", "sparse-start", "sparse-tau",
        "lora-scale", "ref-strength", "cond-aug", "sampler", "shift",
        "video-shift", "audio-shift", "knots", "attention", "lora",
        "latent-upscaler", "first-frame", "last-frame", "still",
        "audio-frozen", "token-reduction", "int8-row-fc2", "vae-bf16",
        "ref-image", "ref-video", "ref-silent-video", "ref-audio",
        "ref-weight-1", "ref-weight-2", "ref-weight-3", "ref-weight-4",
        "ref-weight-5", "ref-weight-6",
    }
    # Console ids that map to a differently-named flat key.
    ALIAS = {"int8_row_fc2": "int8-row-fc2", "token_reduction": "token-reduction",
             "audio_frozen": "audio-frozen", "vae_bf16": "vae-bf16",
             "ref_images": "ref-image", "ref_videos": "ref-video",
             "ref_silent_videos": "ref-silent-video", "ref_audio": "ref-audio",
             "dump_latent": "dump_latent", "init_latent": "init_latent",
             "first_frame": "first-frame", "last_frame": "last-frame",
             "latent_upscaler": "latent-upscaler", "core_reuse": "core-reuse",
             "draft_steps": "draft-steps", "sparse_start": "sparse-start",
             "sparse_tau": "sparse-tau", "lora_scale": "lora-scale",
             "ref_strength": "ref-strength", "cond_aug": "cond-aug",
             "audio_shift": "audio-shift", "vae_compute_mode": "vae-compute-mode",
             "vae_weight_mode": "vae-weight-mode", "vae_tile_pixels": "vae-tile-pixels",
             "cond_cache": "cond-cache"}

    def __init__(self, repo, base, name="resident"):
        self.repo = Path(repo)
        self.binary = self.repo / "h3"
        self.base = base.rstrip("/")
        self.name = name
        self.lock = threading.Lock()
        self.current = None
        self.jobs = []
        (CONSOLE_HOME / "logs").mkdir(parents=True, exist_ok=True)
        (CONSOLE_HOME / "out").mkdir(parents=True, exist_ok=True)

    @property
    def kind(self):
        return "serve"

    def _get(self, path, timeout=5):
        with urllib.request.urlopen(self.base + path, timeout=timeout) as reply:
            return json.loads(reply.read().decode("utf-8"))

    def _post(self, path, payload, timeout=30):
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.base + path, data=body,
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return json.loads(reply.read().decode("utf-8"))

    def backend_status(self):
        try:
            status = self._get("/v1/status")
            return {"mode": "serve", "base": self.base, "online": True,
                    "loaded": bool(status.get("loaded")),
                    "jobs_ok": status.get("jobs_ok", 0),
                    "jobs_failed": status.get("jobs_failed", 0)}
        except Exception as error:
            return {"mode": "serve", "base": self.base, "online": False,
                    "error": str(error)}

    def active(self):
        return self.current if self.current and self.current.rc is None else None

    def _payload(self, values, output):
        # Validate through build(); discard argv/env but keep its checks.
        build(values)
        payload = {"prompt": (values.get("prompt") or "").strip(),
                   "output": str(output)}
        dropped = []
        for item in SCHEMA:
            fid = item["id"]
            if fid in ("prompt", "output", "model_dir", "profile") or \
                    item.get("ignored"):
                continue
            if item.get("env_only") or item.get("env_multi") or \
                    item.get("env_lines") or item.get("raw"):
                if values.get(fid) not in (None, "", False):
                    dropped.append(fid)
                continue
            value = values.get(fid, item.get("default"))
            if value in (None, ""):
                continue
            key = self.ALIAS.get(fid, fid)
            flag = item.get("flag", "--" + fid.replace("_", "-"))
            # Only keys h3_serve.c::serve_params understands. CLI-only knobs
            # (render canvas, oversize, ref-image-size, ...) have no JSON key.
            if flag == "-" or key not in self.FLAT:
                if value not in (None, "", False):
                    dropped.append(fid)
                continue
            if item["kind"] == "bool":
                if value:
                    payload[key] = True
            elif item["kind"] in ("int", "float"):
                payload[key] = int(_check(_num(value, item), item)) \
                    if item["kind"] == "int" else \
                    float("%g" % _check(_num(value, item), item))
            elif item["kind"] == "enum":
                payload[key] = str(value)
            elif item["kind"] == "text":
                payload[key] = str(value).strip()
            elif item["kind"] == "path":
                payload[key] = str(Path(value).expanduser())
            elif item["kind"] == "paths":
                payload[key] = [str(Path(p).expanduser()) for p in value]
        for name in values.get("disable", []) or []:
            if str(name) in DISABLE_FLAGS:
                dropped.append(name)
        for line in (values.get("extra_env") or "").splitlines():
            if line.strip():
                dropped.append("extra_env")
                break
        if (values.get("extra_args") or "").strip():
            dropped.append("extra_args")
        return payload, dropped

    def start(self, values, preset):
        with self.lock:
            if self.active():
                raise BuildError("常驻后端也有任务在跑，等它结束再提交")
            stamp = time.strftime("%Y%m%d-%H%M%S")
            wanted = str(values.get("output") or "").strip()
            output = (safe_path(wanted) or (CONSOLE_HOME / "out" / wanted)) \
                if wanted else (CONSOLE_HOME / "out" / ("h3-%s.mp4" % stamp))
            if not str(output).endswith(".mp4"):
                output = Path(str(output) + ".mp4")
            payload, dropped = self._payload(values, output)
            if dropped:
                raise BuildError("常驻后端不支持这些字段，请改用子进程模式：%s" %
                                 ", ".join(sorted(set(dropped))))
            model_dir = safe_path(values.get("model_dir") or "") or MODEL_ROOT
            job = Job(stamp, [], {}, output, preset, model_dir)
            job.notes = ["resident backend (no weight reload)"]
            self.current = job
            self.jobs.insert(0, job)
            self.jobs = self.jobs[:60]
            threading.Thread(target=self._call, args=(job, payload),
                             daemon=True).start()
            return job

    def _call(self, job, payload):
        handle = open(str(job.log_path), "wb", buffering=0)
        handle.write(("POST /v1/generate %s\n" %
                      json.dumps(payload, ensure_ascii=False)).encode())
        try:
            reply = self._post("/v1/generate", payload, timeout=86400)
            handle.write((json.dumps(reply, ensure_ascii=False) + "\n").encode())
            job.rc = 0 if reply.get("ok") else 1
            if not reply.get("ok"):
                job.notes.append("server error: %s" % reply.get("error"))
        except Exception as error:
            handle.write(("ERROR %s\n" % error).encode())
            job.notes.append("backend error: %s" % error)
            job.rc = 1
        finally:
            job.ended = time.time()
            handle.close()
            if job.output.exists() and job.output.stat().st_size > 0:
                digest = hashlib.md5()
                with open(str(job.output), "rb") as source:
                    for block in iter(lambda: source.read(1 << 20), b""):
                        digest.update(block)
                Path(str(job.output) + ".md5").write_text(digest.hexdigest())
            self._append_history(job)

    # Shared plumbing with Runner
    stop = Runner.stop
    get = Runner.get
    _append_history = Runner._append_history


def history_rows(limit=40):
    path = CONSOLE_HOME / "history.jsonl"
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(errors="replace").splitlines()[-500:]:
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    return list(reversed(rows))[:limit]


def user_presets():
    path = CONSOLE_HOME / "presets.json"
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text())
    except ValueError:
        return []


# --------------------------------------------------------------------------
# paths
# --------------------------------------------------------------------------

def allowed_roots():
    return [REPO.resolve(), CONSOLE_HOME.resolve(), (HOME / "models").resolve(),
            (HOME / "Desktop").resolve(), (HOME / "Downloads").resolve(),
            (HOME / "Movies").resolve()]


def safe_path(raw):
    if not raw or not str(raw).strip():
        return None
    try:
        candidate = Path(os.path.expanduser(str(raw).strip())).resolve()
    except (OSError, RuntimeError):
        return None
    for root in allowed_roots():
        if candidate == root or str(candidate).startswith(str(root) + os.sep):
            return candidate
    return None


_LIFT_PYTHON = None


def lift_python():
    """Find an interpreter that has the upscaler's torch/safetensors/einops."""
    global _LIFT_PYTHON
    if _LIFT_PYTHON:
        return _LIFT_PYTHON
    override = os.environ.get("H3_LIFT_PYTHON")
    candidates = [override] if override else [
        str(HOME / "mlxgen-venv" / "bin" / "python"), sys.executable,
        "/opt/homebrew/bin/python3"]
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    for candidate in candidates:
        if not candidate:
            continue
        resolved = candidate if Path(candidate).exists() else shutil.which(candidate)
        if not resolved:
            continue
        try:
            done = subprocess.run([resolved, "-c",
                                   "import torch, safetensors, einops"],
                                  capture_output=True, text=True, env=environment,
                                  timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if done.returncode == 0:
            _LIFT_PYTHON = resolved
            return resolved
    raise BuildError("找不到带 torch/safetensors/einops 的解释器；用 H3_LIFT_PYTHON 指定"
                     "（本机为 ~/mlxgen-venv/bin/python）")


def run_latent_lift(dump, width, height):
    """Node-lift a pass-1 dump onto the tail canvas. Returns path, argv, log."""
    source = safe_path(dump)
    if source is None or not source.is_file():
        raise BuildError("一采 dump 不存在或不在允许目录里：%s" % dump)
    if not LIFT_SCRIPT.is_file():
        raise BuildError("找不到 latent 放大器脚本：%s（可用 H3_LIFT_SCRIPT 指定）"
                         % LIFT_SCRIPT)
    try:
        width, height = int(width), int(height)
    except (TypeError, ValueError):
        raise BuildError("目标画布必须是整数像素")
    if width < 16 or height < 16 or width % 16 or height % 16:
        raise BuildError("目标画布必须都是 16 的倍数（latent 网格）")
    target = CONSOLE_HOME / "latent" / (source.stem + ".lifted.bin")
    command = [lift_python(), str(LIFT_SCRIPT), str(source), "-o", str(target),
               "--height", str(height // 16), "--width", str(width // 16)]
    environment = dict(os.environ)
    # WorkBuddy injects PYTHONPATH/sitecustomize; the upscaler wants a clean
    # interpreter. H3_LIFT_PYTHON selects the python that has torch installed.
    environment.pop("PYTHONPATH", None)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        done = subprocess.run(command, capture_output=True, text=True,
                              env=environment, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise BuildError("node lift 启动失败：%s" % error)
    if done.returncode != 0 or not target.is_file():
        tail = (done.stderr or done.stdout or "").strip()[-600:]
        raise BuildError("node lift 失败（rc=%d）：%s" % (done.returncode, tail))
    return str(target), " ".join(command), (done.stdout or "").strip()


def browse(directory, kinds):
    if not directory:
        directory = str(LORA_ROOT)
    target = safe_path(directory)
    if target is None or not target.is_dir():
        raise BuildError("只能浏览仓库、~/models、~/.h3-console、桌面/下载 下的目录")
    wanted = tuple(k for k in (kinds or []) if k)
    dirs, files = [], []
    try:
        entries = sorted(target.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        raise BuildError("读不到 %s" % target)
    for entry in entries:
        if entry.name.startswith("."):
            continue
        if entry.is_dir():
            dirs.append(entry.name)
        elif not wanted or entry.suffix.lower() in wanted:
            files.append({"name": entry.name, "path": str(entry),
                          "bytes": entry.stat().st_size})
    return {"dir": str(target), "parent": str(target.parent), "dirs": dirs,
            "files": files}


def lora_choices(limit=14):
    """The adapters actually installed, newest first, so the operator never
    types a path."""
    found = []
    for root in (PIKA, REGEN, LORA_ROOT):
        if root.exists():
            found += list(root.glob("*.safetensors"))
    if TAOMATE.exists():
        found += [TAOMATE]
    found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [{"name": p.name, "path": str(p), "mb": round(
        p.stat().st_size / 2 ** 20, 1)} for p in found[:limit]]


def _low_power_mode():
    """macOS Low Power Mode halves the measured denoise throughput; surface it."""
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.run(["pmset", "-g"], capture_output=True,
                             text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = re.search(r"^\s*powermode\s+(\d+)\s*$", out, re.M)
    return match.group(1) == "1" if match else False


def _ffmpeg_path():
    candidate = os.environ.get("H3_FFMPEG") or shutil.which("ffmpeg")
    return candidate if candidate and Path(candidate).is_file() else None


def device_info(runner):
    try:
        out = subprocess.run([str(runner.binary), "--info", "-d", str(MODEL_ROOT)],
                             capture_output=True, text=True, timeout=90).stdout
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"error": "h3 --info 跑不起来：%s" % error}
    info = {}
    for line in out.splitlines():
        if line.startswith("h3-metal"):
            info["version"] = line.strip()
        match = re.match(r"^\s*Device:\s*(.+)$", line)
        if match:
            info["device"] = match.group(1).strip()
        match = re.match(r"^\s*([A-Za-z][A-Za-z /]{3,30}?)\s{2,}"
                         r"([\d.]+ ?[A-Za-z]{1,4}|yes|no)\s*$", line)
        if match:
            info[match.group(1).strip()] = match.group(2).strip()
    cache_bytes = 0
    if INT8_CACHE.exists():
        cache_bytes = sum(f.stat().st_size for f in INT8_CACHE.rglob("*")
                          if f.is_file())
    return {"info": info, "cache_bytes": cache_bytes,
            "cache_variants": len([p for p in INT8_CACHE.iterdir()
                                   if p.is_dir()]) if INT8_CACHE.exists() else 0,
            "binary": str(runner.binary),
            "binary_mtime": int(runner.binary.stat().st_mtime),
            "console_home": str(CONSOLE_HOME), "model_dir": str(MODEL_ROOT),
            "low_power": _low_power_mode(), "ffmpeg": _ffmpeg_path(),
            "backend": runner.backend_status()
                       if hasattr(runner, "backend_status") else
                       {"mode": "subprocess", "online": True},
            "lift_script": str(LIFT_SCRIPT) if LIFT_SCRIPT.is_file() else None,
            "raw": out[:4000]}


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------


class Handler(BaseHTTPRequestHandler):
    runner = None
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, content="application/json; charset=utf-8",
              extra=None):
        if isinstance(body, bytes):
            data = body
        elif isinstance(body, str):
            data = body.encode("utf-8")
        else:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _json_body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except ValueError:
            raise BuildError("请求体不是合法 JSON")

    def _query(self):
        return urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        query = self._query()
        try:
            if path in ("/", "/index.html"):
                self._send(200, page_html(), "text/html; charset=utf-8")
            elif path == "/api/schema":
                self._send(200, {"schema": SCHEMA, "tiers": TIERS,
                                 "presets": PRESETS, "custom": user_presets(),
                                 "chips": CHIPS, "canvas": CANVAS_CHIPS,
                                 "loras": lora_choices(),
                                 "model_dir": str(MODEL_ROOT),
                                 "console_home": str(CONSOLE_HOME),
                                 "lora_root": str(LORA_ROOT),
                                 "defaults": dict((item["id"], item["default"])
                                                  for item in SCHEMA),
                                 "labels": dict((item["id"], item["label"])
                                                for item in SCHEMA),
                                 "frames_hint": "22 / 39 / 56 / 107 / 124 / 243 / 362"})
            elif path == "/api/backend":
                self._send(200, self.runner.backend_status()
                           if hasattr(self.runner, "backend_status") else
                           {"mode": "subprocess", "online": True,
                            "base": str(self.runner.binary)})
            elif path == "/api/build":
                values = json.loads(query.get("values", ["{}"])[0])
                try:
                    argv, env = build(values)
                except BuildError as error:
                    # Previewing is not an action: answer 200 and let the page
                    # show the reason inline instead of a failed request.
                    self._send(200, {"error": str(error)})
                    return
                output = CONSOLE_HOME / "out" / "h3-<时间戳>.mp4"
                self._send(200, {"argv": argv, "env": env,
                                 "command": command_text(
                                     self.runner.binary,
                                     safe_path(values.get("model_dir") or "") or
                                     MODEL_ROOT, output, argv, env)})
            elif path == "/api/status":
                job = self.runner.get(query.get("id", [""])[0]) or self.runner.active()
                self._send(200, job.snapshot() if job else {"running": False,
                                                            "phases": {}})
            elif path == "/api/history":
                self._send(200, {"rows": history_rows(),
                                 "active": bool(self.runner.active())})
            elif path == "/api/info":
                self._send(200, device_info(self.runner))
            elif path == "/api/browse":
                self._send(200, browse(query.get("dir", [""])[0],
                                       query.get("kind", [""])[0].split(",")))
            elif path == "/api/file":
                self._serve_file(safe_path(query.get("path", [""])[0]))
            else:
                self._send(404, {"error": "not found"})
        except BuildError as error:
            self._send(400, {"error": str(error)})
        except ValueError as error:
            self._send(400, {"error": "参数解析失败：%s" % error})

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        try:
            body = self._json_body()
            if path == "/api/run":
                job = self.runner.start(body.get("values") or {},
                                        body.get("preset"))
                self._send(200, {"id": job.id, "output": str(job.output),
                                 "command": job.snapshot()["command"]})
            elif path == "/api/stop":
                job = self.runner.get(str(body.get("id", "")))
                self._send(200, {"stopped": self.runner.stop(job)})
            elif path == "/api/verify":
                job = self.runner.get(str(body.get("id", "")))
                got = job.md5() if job else None
                expect = str(body.get("expect_md5") or "")
                self._send(200, {"md5": got, "expect": expect,
                                 "match": bool(got and expect and got == expect)})
            elif path == "/api/lift":
                lifted, command, log = run_latent_lift(
                    str(body.get("dump") or ""), body.get("width"),
                    body.get("height"))
                self._send(200, {"ok": True, "path": lifted,
                                 "command": command, "log": log})
            elif path == "/api/presets":
                name = str(body.get("name") or "").strip()
                if not name:
                    raise BuildError("预设名不能为空")
                rows = [row for row in user_presets() if row.get("name") != name]
                rows.insert(0, {"name": name, "values": body.get("values") or {}})
                (CONSOLE_HOME / "presets.json").write_text(
                    json.dumps(rows[:40], ensure_ascii=False, indent=1))
                self._send(200, {"saved": True, "count": len(rows)})
            else:
                self._send(404, {"error": "not found"})
        except BuildError as error:
            self._send(400, {"error": str(error)})

    def _serve_file(self, path):
        if path is None or not path.is_file():
            self._send(404, {"error": "没有这个文件，或不在允许的目录里"})
            return
        size = path.stat().st_size
        kind = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        start, end = 0, size - 1
        header = self.headers.get("Range")
        if header:
            match = re.match(r"bytes=(\d*)-(\d*)", header)
            if match:
                start = int(match.group(1) or 0)
                end = int(match.group(2)) if match.group(2) else size - 1
            else:
                header = None
            start = min(start, max(0, size - 1))
            end = min(end, size - 1)
        length = max(0, end - start + 1)
        self.send_response(206 if header else 200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        if header:
            self.send_header("Content-Range", "bytes %d-%d/%d" % (start, end, size))
        self.end_headers()
        if self.command == "HEAD":
            return
        with open(str(path), "rb") as source:
            source.seek(start)
            remaining = length
            while remaining > 0:
                block = source.read(min(1 << 20, remaining))
                if not block:
                    break
                self.wfile.write(block)
                remaining -= len(block)


PAGE_PATH = Path(__file__).resolve().parent / "h3_console.html"


def page_html():
    """The console page is a sibling file so it can be edited and reloaded
    without restarting the server."""
    try:
        return PAGE_PATH.read_text(encoding="utf-8")
    except OSError as error:
        return "<h1>\u7f3a\u5c11 %s\uff1a%s</h1>" % (PAGE_PATH, error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8631)
    parser.add_argument("--repo", default=str(REPO))
    parser.add_argument("--backend", choices=("subprocess", "serve"),
                        default="subprocess",
                        help="subprocess = spawn h3 per job (default); "
                             "serve = reuse a resident h3 serve process")
    parser.add_argument("--serve-port", type=int, default=8718,
                        help="port of h3 serve when --backend serve")
    args = parser.parse_args()
    repo = Path(args.repo).resolve()
    if not (repo / "h3").exists():
        sys.exit("找不到 %s/h3，先 make" % repo)
    if args.backend == "serve":
        base = "http://127.0.0.1:%d" % args.serve_port
        Handler.runner = ServeRunner(repo, base)
        backend_note = "resident server %s (start it first: h3 serve -d MODEL)" % base
    else:
        Handler.runner = Runner(repo)
        backend_note = "subprocess (loads weights per job)"
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print("h3 console  http://127.0.0.1:%d\n  repo %s\n  data %s\n  backend %s"
          % (args.port, repo, CONSOLE_HOME, backend_note), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
