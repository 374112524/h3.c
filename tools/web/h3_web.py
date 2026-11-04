#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""h3.c web console: one page for every knob the engine exposes.

    python3 tools/web/h3_web.py [--port 8631] [--repo .]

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
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOME = Path.home()
CONSOLE_HOME = Path(os.environ.get("H3_CONSOLE_HOME", str(HOME / ".h3-console")))
MODEL_ROOT = Path(os.environ.get("H3_MODEL_ROOT", str(HOME / "models" / "MiniMax-H3")))
LORA_ROOT = HOME / "models" / "h3-loras"
TAOMATE = HOME / "models" / "TaoMate-H3" / "adapter_model.safetensors"
INT8_CACHE = HOME / "models" / "h3-cache"
PIKA = LORA_ROOT / "pika"
PROGRESS_RE = re.compile(r"([A-Za-z][A-Za-z /]{2,28}?)\s+(\d+)/(\d+)")
REPO = Path(__file__).resolve().parent.parent.parent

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
        field("vae_bf16", "BF16 解码 VAE", "bool", "core", False, flag="--vae-bf16",
              hint="实测 1344x768/56f：240s → 70s（3.40x），live 9.55 → 4.81 GiB。"
                   "抽卡建议开；正式交付可留 F32"),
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
              kinds=[".png", ".jpg"],
              hint="面积 ≤414720px（如 864x480）时跨画布不变，可安全携带 conditioning"),
        field("ref_image_size", "参考图尺寸策略", "enum", "media", None,
              options=["match", "max"], flag="--ref-image-size"),
        field("ref_videos", "参考视频（含内嵌音频）", "paths", "media", [],
              kinds=[".mp4", ".mov"]),
        field("ref_silent_videos", "参考视频（静音）", "paths", "media", [],
              kinds=[".mp4", ".mov"]),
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
              hint="留空=不启用。实测逐位一致；本机 72 GiB 已建，载入 90s→56s"),
        field("cond_cache", "conditioning 缓存目录", "text", "speed", "",
              env_only="H3_COND_CACHE", hint="实测逐位一致"),
        field("cond_carry", "跨画布携带 conditioning", "bool", "speed", False,
              env_only="H3_COND_CARRY_ACROSS_CANVAS",
              hint="只在参考媒体面积 ≤414720px 时安全，否则静默塞进小画布"),
    ]


def twopass_fields():
    return [
        field("dump_latent", "一采落盘路径", "text", "twopass", "",
              flag="--dump-latent", hint="给了一采就存 joint latent，供二采吃"),
        field("init_latent", "二采输入 latent", "text", "twopass", "",
              flag="--init-latent"),
        field("refine_pixels", "像素域往返", "bool", "twopass", False,
              flag="--refine-pixels", hint="实测干净但比原生软，代价 20.4 分钟"),
        field("audio_frozen", "音频冻结", "bool", "twopass", False,
              flag="--audio-frozen", env=[("H3_AUDIO_FROZEN", "1")]),
        field("lift_rho", "一致性 lift 比例", "float", "twopass", None, min=0.0,
              max=1.0, flag="--lift-rho"),
        field("lift_wmin", "lift 权重下限", "float", "twopass", None, min=0.0,
              max=2.0, flag="--lift-wmin"),
        field("lift_wmax", "lift 权重上限", "float", "twopass", None, min=0.0,
              max=2.0, flag="--lift-wmax"),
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
     "note": "约 3.0 分钟看构图、听台词，选中稿再付 768p 尾",
     "values": {"prompt": S17, "width": 864, "height": 480, "frames": 56, "steps": 4,
                "sampler": "renoise", "knots": "1000,875,750,625,500",
                "lora": str(PIKA / "pika_h3_flex_fl2va_comfy_bf16.safetensors"),
                "vae_bf16": True, "int8_cache": str(INT8_CACHE),
                "dump_latent": str(CONSOLE_HOME / "latent" / "pass1.bin"),
                "cond_cache": str(CONSOLE_HOME / "cond"), "profile": True}},
    {"name": "二采尾 2步 @768p", "expect_md5": None,
     "note": "吃一采 dump：σ=0.923 起两步干净，一步会偏色",
     "values": {"prompt": S17, "width": 1344, "height": 768, "frames": 56, "steps": 2,
                "sampler": "euler", "knots": "500,125,0", "audio_frozen": True,
                "init_latent": str(CONSOLE_HOME / "latent" / "pass1.bin"),
                "vae_bf16": True, "int8_cache": str(INT8_CACHE),
                "cond_cache": str(CONSOLE_HOME / "cond"), "cond_carry": True,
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
                "dump": self.dump, "command": command_text(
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
                self._send(200, PAGE, "text/html; charset=utf-8")
            elif path == "/api/schema":
                self._send(200, {"schema": SCHEMA, "tiers": TIERS,
                                 "presets": PRESETS, "custom": user_presets(),
                                 "model_dir": str(MODEL_ROOT),
                                 "console_home": str(CONSOLE_HOME),
                                 "lora_root": str(LORA_ROOT),
                                 "frames_hint": "22 / 39 / 56 / 107 / 124 / 243 / 362"})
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


PAGE = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>h3.c 控制台</title>
<style>
:root{--bg:#0f1115;--panel:#171a21;--line:#262b36;--fg:#dfe4ee;--dim:#8b95a7;
--accent:#63c8a4;--warn:#e8b04b;--bad:#e86a5a}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
font:14px/1.5,-apple-system,"SF Pro Text","PingFang SC",sans-serif}
header{position:sticky;top:0;z-index:9;background:#0f1115f2;backdrop-filter:blur(8px);
border-bottom:1px solid var(--line);padding:9px 16px;display:flex;gap:10px;
align-items:center;flex-wrap:wrap}
h1{font-size:15px;margin:0;font-weight:600}
main{display:grid;grid-template-columns:minmax(430px,1.15fr) minmax(400px,1fr);
gap:14px;padding:14px 16px;align-items:start}
section{background:var(--panel);border:1px solid var(--line);border-radius:10px;
padding:11px 13px;margin-bottom:13px}
legend{font-size:11px;color:var(--dim);text-transform:uppercase;letter-spacing:.08em}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(196px,1fr));
gap:9px 12px;margin-top:8px}
label{display:flex;flex-direction:column;gap:3px;font-size:12px;color:var(--dim)}
label.full{grid-column:1/-1}
input,select,textarea{background:#0d0f14;color:var(--fg);border:1px solid var(--line);
border-radius:6px;padding:6px 8px;font:inherit;min-width:0;width:100%}
textarea{min-height:66px;resize:vertical;font-family:ui-monospace,Menlo,monospace;
font-size:12px}
input[type=checkbox]{width:15px;height:15px;align-self:flex-start}
button{background:#20263a;color:var(--fg);border:1px solid var(--line);
border-radius:7px;padding:6px 12px;font:inherit;cursor:pointer}
button:hover{border-color:#3b4660}
button.go{background:var(--accent);color:#07130d;font-weight:650;border:0}
button.stop{background:var(--bad);color:#fff;border:0}
.chip{border:1px solid var(--line);border-radius:999px;padding:4px 10px;font-size:12px;
cursor:pointer;background:#12151b;color:var(--dim)}
.chip:hover{color:var(--fg);border-color:var(--accent)}
pre{margin:0;background:#0b0d11;border:1px solid var(--line);border-radius:8px;
padding:9px 11px;font:11.5px/1.45,ui-monospace,Menlo,monospace;white-space:pre-wrap;
word-break:break-all}
.log{max-height:250px;color:#a9b4c6;overflow:auto}
.bar{height:5px;background:#0b0d11;border-radius:4px;overflow:hidden;margin:3px 0 8px}
.bar>i{display:block;height:100%;background:var(--accent);transition:width .6s}
.k{color:var(--dim);font-size:12px}
video{width:100%;border-radius:8px;background:#000;margin-top:8px}
.ok{color:var(--accent)}.bad{color:var(--bad)}.warn{color:var(--warn)}
details summary{cursor:pointer;color:var(--dim);font-size:11px;
text-transform:uppercase;letter-spacing:.08em;margin-bottom:6px}
.hist{width:100%;border-collapse:collapse;font-size:11.5px}
.hist td{padding:4px 5px;border-top:1px solid var(--line);vertical-align:top}
.hist td.c{color:var(--dim);white-space:nowrap}
.multi{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));
gap:2px 10px;font-size:11px;color:var(--dim);margin-top:6px}
.multi>span{display:flex;gap:5px;align-items:center}
.multi input{width:auto}
.hint{font-size:11px;color:#6f7a8c;grid-column:1/-1}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.pick{display:flex;gap:6px;margin-bottom:8px}
</style></head><body>
<header>
<h1>h3.c 控制台</h1>
<span id="doctor" class="k">读取设备信息…</span>
<span style="flex:1"></span>
<button class="go" id="run">开始生成</button>
<button class="stop" id="kill" style="display:none">停止</button>
<button id="save">存为预设</button>
</header>
<main><div id="form"></div>
<div>
<section><legend>实测配方</legend><div class="row" id="presets"></div>
<div class="k" id="presetnote" style="margin-top:6px"></div></section>
<section><legend>命令预览（实际执行的就是它）</legend><pre id="cmd">—</pre>
<div class="row" style="margin-top:7px"><button id="copy">复制命令</button>
<span class="k" id="envnote"></span></div></section>
<section><legend>运行状态</legend><div id="status" class="k">空闲</div>
<pre class="log" id="log" style="margin-top:8px">（还没跑过）</pre></section>
<section><legend>结果</legend><div id="result" class="k">—</div></section>
<section><legend>历史</legend><table class="hist" id="history"></table></section>
</div></main>
<div id="picker" style="display:none;position:fixed;inset:0;background:#000a;z-index:20;
padding:6vh 8vw">
 <div style="background:var(--panel);border:1px solid var(--line);border-radius:10px;
 padding:14px;max-height:86vh;overflow:auto">
  <div class="row"><b id="pkdir"></b><span style="flex:1"></span>
  <button id="pkup">上级</button><button id="pkclose">关闭</button></div>
  <div id="pklist" style="margin-top:10px"></div>
 </div></div>
<script>
let SCHEMA=[],TIERS=[],state={},active=null,timer=null,CUSTOM=[],PRESETS=[];
const $=id=>document.getElementById(id);
const H=()=>location.origin;
async function get(u){const r=await fetch(H()+u);return r.json();}
async function post(u,b){const r=await fetch(H()+u,{method:'POST',
  headers:{'Content-Type':'application/json'},body:JSON.stringify(b||{})});
  return r.json();}
function defaults(){state={};for(const f of SCHEMA)
  state[f.id]=Array.isArray(f.default)?f.default.slice():f.default;}
async function boot(){
  const d=await get('/api/schema');
  SCHEMA=d.schema;TIERS=d.tiers;PRESETS=d.presets;CUSTOM=d.custom||[];
  window.PATHS=d;window.SCHEMA_BY_ENV={};
  for(const f of SCHEMA)if(f.env_only)window.SCHEMA_BY_ENV[f.env_only]=f;
  defaults();renderForm();renderPresets();doctor();history();update();
}
function renderForm(){
  const box=$('form');box.innerHTML='';
  for(const [tier,name] of TIERS){
    const items=SCHEMA.filter(f=>f.tier===tier);if(!items.length)continue;
    const sec=document.createElement('section');let host=sec;
    if(tier==='adv'){const det=document.createElement('details');
      const sum=document.createElement('summary');
      sum.textContent=name+'（诊断与内核开关，默认收起）';det.append(sum);
      sec.append(det);host=det;}
    else{const head=document.createElement('legend');head.textContent=name;sec.append(head);}
    const grid=document.createElement('div');grid.className='grid';
    for(const f of items)grid.append(control(f));
    host.append(grid);box.append(sec);}
}
function control(f){
  const wrap=document.createElement('label');
  if(f.kind==='text'||f.kind==='envlines'||f.kind==='paths'||f.kind==='path'||
     f.kind==='multiselect') wrap.className='full';
  const cap=document.createElement('span');cap.textContent=f.label;wrap.append(cap);
  let el;
  if(f.kind==='bool'){
    el=document.createElement('input');el.type='checkbox';el.checked=!!state[f.id];
    el.onchange=()=>{state[f.id]=el.checked;update();};
  }else if(f.kind==='enum'){
    el=document.createElement('select');
    const blank=document.createElement('option');blank.value='';blank.textContent='默认';
    el.append(blank);
    for(const o of (f.options||[])){const op=document.createElement('option');
      op.value=o;op.textContent=String(o);el.append(op);}
    el.value=state[f.id]==null?'':String(state[f.id]);
    el.onchange=()=>{const v=el.value;state[f.id]=v===''?null:
      (f.options.some(o=>String(o)===v)&&!isNaN(Number(v))?Number(v):v);update();};
  }else if(f.kind==='multiselect'){
    el=document.createElement('div');el.className='multi';
    const chosen=new Set(state[f.id]||[]);
    for(const name of (f.options||[])){
      const s=document.createElement('span'),cb=document.createElement('input');
      cb.type='checkbox';cb.checked=chosen.has(name);
      cb.onchange=()=>{const cur=new Set(state[f.id]||[]);
        cb.checked?cur.add(name):cur.delete(name);state[f.id]=[...cur];update();};
      s.append(cb,document.createTextNode(name.replace(/^H3_DISABLE_/,'')));el.append(s);}
    wrap.append(el);if(f.hint)wrap.append(hint(f));return wrap;
  }else if(f.kind==='path'||f.kind==='paths'){
    el=document.createElement('textarea');el.rows=f.kind==='paths'?2:1;
    el.value=(Array.isArray(state[f.id])?state[f.id]:
      (state[f.id]?[state[f.id]]:[])).join('\n');
    el.placeholder='一行一个路径，或用下面的选择器';
    el.oninput=()=>{readPaths(f,el);update();};
    const pick=document.createElement('button');pick.type='button';
    pick.textContent='浏览文件';pick.onclick=()=>openPicker(f,el);
    wrap.append(el,pick);if(f.hint)wrap.append(hint(f));return wrap;
  }else if(f.kind==='text'||f.kind==='envlines'){
    el=document.createElement(f.multiline||f.kind==='envlines'?'textarea':'input');
    el.rows=3;
    if(f.raw)el.placeholder='--use-slower-bf16-mlp …';
    el.value=state[f.id]||'';el.oninput=()=>{state[f.id]=el.value;update();};
  }else{
    el=document.createElement('input');el.type='number';
    if(f.min!=null)el.min=f.min;if(f.max!=null)el.max=f.max;
    if(f.stepv)el.step=f.stepv;else if(f.kind==='float')el.step='any';
    el.value=state[f.id]==null?'':state[f.id];
    el.oninput=()=>{state[f.id]=el.value===''?null:Number(el.value);update();};
  }
  wrap.append(el);if(f.hint)wrap.append(hint(f));return wrap;
}
function hint(f){const d=document.createElement('div');d.className='hint';
  d.textContent=f.hint;return d;}
function readPaths(f,el){
  const list=el.value.split('\n').map(s=>s.trim()).filter(Boolean);
  state[f.id]=f.kind==='paths'?list:(list[0]||'');
}
function renderPresets(){
  const box=$('presets');box.innerHTML='';
  for(const row of PRESETS.concat(CUSTOM)){
    const b=document.createElement('span');b.className='chip';
    b.textContent=(CUSTOM.includes(row)?'★ ':'')+row.name;
    b.onclick=()=>applyPreset(row);box.append(b);}
}
function applyPreset(row){
  defaults();Object.assign(state,row.values||{});window.CURRENT=row;
  renderForm();update();
  $('presetnote').textContent=row.note||'';
}
async function update(){
  try{
    if(!(state.prompt||'').trim()){$('cmd').textContent=
      '（填了提示词，这里就变成实际执行的那条命令）';
      $('envnote').textContent='';return;}
    const d=await get('/api/build?values='+encodeURIComponent(JSON.stringify(state)));
    if(d.error){$('cmd').textContent='× '+d.error;$('envnote').textContent='';return;}
    $('cmd').textContent='$ '+d.command;
    const keys=Object.keys(d.env||{});
    $('envnote').textContent=keys.length?'env: '+keys.map(k=>k+'='+d.env[k]).join('  '):
      '（无附加 env）';
  }catch(e){$('cmd').textContent='× '+e;}
}
async function doctor(){
  const d=await get('/api/info');
  if(d.error){$('doctor').innerHTML='<span class=bad>'+d.error+'</span>';return;}
  const i=d.info||{};
  $('doctor').innerHTML=(i.device||'?')+' · '+(i['recommended GPU set']||'?')+
    ' 工作集 · int8 缓存 '+(d.cache_bytes?(d.cache_bytes/2**30).toFixed(0)+' GiB / '
    +d.cache_variants+' 变体':'未建')+' · 引擎 '+(i.version||'?');
  if(!d.binary_mtime)$('doctor').innerHTML+=' <span class=bad>（h3 未编译）</span>';
}
async function startRun(){
  const r=await post('/api/run',{values:state,
    preset:(window.CURRENT||{}).name||null});
  if(r.error){$('status').innerHTML='<span class=bad>× '+r.error+'</span>';return;}
  active=r.id;$('kill').style.display='';$('result').textContent='—';poll();
}
function bars(phases){
  const rows=Object.entries(phases||{});
  if(!rows.length)return '';
  return rows.map(([name,pair])=>{
    const pct=pair[1]?Math.round(100*pair[0]/pair[1]):0;
    return '<div class=k>'+name+' &nbsp;'+pair[0]+'/'+pair[1]+'</div>'+
      '<div class=bar><i style="width:'+pct+'%"></i></div>';}).join('');
}
async function poll(){
  clearTimeout(timer);
  const s=await get('/api/status?id='+encodeURIComponent(active||''));
  if(!s.id){$('status').textContent='空闲';return;}
  const running=s.running;
  $('status').innerHTML=(running?'<b class=ok>运行中</b> ':'<b>'+
    (s.rc===0?'完成':'结束 rc='+s.rc)+'</b> ')+s.seconds+' s · '+
    '<span class=k>'+(s.preset||'自定义')+'</span>'+
    (s.notes&&s.notes.length?'<div class=warn>'+s.notes.slice(-3).join('<br>')+
      '</div>':'')+bars(s.phases)+
    '<div class=k style="margin-top:6px">'+(s.command||'')+'</div>';
  $('log').textContent=s.log||'（日志为空）';$('log').scrollTop=$('log').scrollHeight;
  if(running){timer=setTimeout(poll,1500);return;}
  $('kill').style.display='none';showResult(s);history();
}
async function showResult(s){
  if(!s.md5){$('result').innerHTML='<span class=bad>没有产出文件</span>'+
    '<div class=k>看上面的日志尾部；常见原因是画布/步数/参数被引擎拒绝，或权重路径不对。</div>';
    return;}
  const exp=(window.CURRENT||{}).expect_md5;
  let verdict='';
  if(exp){
    const v=await post('/api/verify',{id:s.id,expect_md5:exp});
    verdict=v.match?'<span class=ok>与锚点逐位一致 ✓</span>':
      '<span class=bad>与锚点不符（期望 '+exp.slice(0,10)+'…）</span>';
  }
  const tail=s.dump?'<div class=row style="margin-top:8px"><button id="totail">'+
    '用这份 dump 跑二采尾</button><span class=k>'+s.dump+'</span></div>':'';
  $('result').innerHTML='<span class=k>'+s.output+'</span><br>'+
    '<span class=k>md5 '+s.md5+'</span> '+verdict+tail+
    '<video controls preload="metadata" src="'+H()+'/api/file?path='+
      encodeURIComponent(s.output)+'"></video>';
  const btn=$('totail');
  if(btn)btn.onclick=()=>{
    const tail=PRESETS.find(p=>p.name.indexOf('二采尾')===0);
    if(!tail)return;applyPreset(tail);state.init_latent=s.dump;state.dump_latent='';
    renderForm();update();$('status').innerHTML='<b class=ok>已载入二采尾配方</b>'+
      '<div class=k>init_latent = '+s.dump+'</div>';};
}
async function history(){
  const d=await get('/api/history');
  $('history').innerHTML=(d.rows||[]).map((r,i)=>{
    const t=stampText(r.id);
    return '<tr><td class=c>'+t+'</td><td class=c>'+Math.round(r.seconds)+'s</td>'+
      '<td>'+esc(r.preset||'自定义')+'</td><td class=c>'+
      (r.rc===0?'<span class=ok>ok</span>':'<span class=bad>rc='+r.rc+'</span>')+
      '</td><td class=c>'+(r.md5?r.md5.slice(0,10):'-')+'</td>'+
      '<td><button data-i="'+i+'">载入</button> '+
      (r.output?'<a class=k href="/api/file?path='+encodeURIComponent(r.output)+
        '">片</a>':'')+'</td></tr>';}).join('')||'<tr><td class=c>还没有记录</td></tr>';
  for(const b of $('history').querySelectorAll('button'))b.onclick=()=>{
    const row=(d.rows||[])[Number(b.dataset.i)];if(!row)return;
    defaults();loadArgv(row.argv||[]);loadEnv(row.env||{});
    window.CURRENT={name:row.preset||''};renderForm();update();
    $('presetnote').textContent='来自历史 '+row.id+'，输出 '+row.output;};
}
function stampText(id){
  const m=/^(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})$/.exec(id||'');
  return m?(m[2]+'/'+m[3]+' '+m[4]+':'+m[5]):(id||'');
}
function esc(s){return String(s==null?'':s).replace(/[&<>"]/g,c=>
  ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
function loadArgv(argv){
  for(let i=0;i<argv.length;i++){
    const tok=argv[i];
    if(tok==='-p'){state.prompt=argv[++i]||'';continue;}
    if(tok==='-o'){state.output=argv[++i]||'';continue;}
    if(!tok.startsWith('--'))continue;
    const f=BY_FLAG(tok);if(!f)continue;
    if(f.kind==='bool'){state[f.id]=true;continue;}
    const next=argv[i+1]==null?'':argv[i+1];
    if(next.startsWith('--')||next===''){state[f.id]=f.kind==='bool';continue;}
    if(f.kind==='paths'){const list=state[f.id].slice();
      while(i+1<argv.length&&!String(argv[i+1]).startsWith('--'))
        list.push(argv[++i]);state[f.id]=list;}
    else if(f.kind==='path'||f.kind==='text'){state[f.id]=next;i++;}
    else if(f.kind==='enum'){const v=next;state[f.id]=
      (f.options||[]).some(o=>String(o)===v)&&!isNaN(Number(v))?Number(v):v;i++;}
    else {state[f.id]=Number(next);i++;}
  }
}
function BY_FLAG(tok){for(const f of SCHEMA)if(f.flag===tok)return f;return null;}
function loadEnv(env){
  for(const [name,value] of Object.entries(env||{})){
    const f=(window.SCHEMA_BY_ENV||{})[name];
    if(f){state[f.id]=f.kind==='float'?Number(value):
      (f.env_value?Object.keys(f.env_value).find(k=>f.env_value[k]===value)||value
        :value);}
    else if(/^H3_DISABLE_/.test(name)){
      const list=new Set(state.disable||[]);list.add(name);state.disable=[...list];}
  }
}
async function openPicker(f,el){
  window.PICK={f:f,el:el};
  $('picker').style.display='';
  await listBrowse(f.root||(window.PATHS.lora_root));
}
async function listBrowse(dir){
  const kinds=(window.PICK.f.kinds||[]).join(',');
  const d=await get('/api/browse?dir='+encodeURIComponent(dir)+'&kind='+kinds);
  if(d.error){$('pklist').innerHTML='<span class=bad>'+esc(d.error)+'</span>';
    window.LASTDIR=dir;return;}
  window.LASTDIR=d.dir;$('pkdir').textContent=d.dir;
  const list=$('pklist');list.innerHTML='';
  for(const name of d.dirs){
    const b=document.createElement('div');b.className='chip';b.style.display=
      'inline-block';b.style.margin='3px';b.textContent='▸ '+name;
    b.onclick=()=>listBrowse(d.dir+'/'+name);list.append(b);}
  for(const row of d.files){
    const b=document.createElement('div');b.className='chip';b.style.display=
      'inline-block';b.style.margin='3px';
    b.textContent=row.name+'  ('+(row.bytes/2**20).toFixed(row.bytes>2**20?1:0)+' MiB)';
    b.onclick=()=>{choosePath(row.path);};list.append(b);}
  if(!d.dirs.length&&!d.files.length)list.innerHTML='<span class=k>空目录</span>';
}
function choosePath(path){
  const f=window.PICK.f,el=window.PICK.el;
  if(f.kind==='paths'){
    const list=el.value.split('\n').map(s=>s.trim()).filter(Boolean);
    if(!list.includes(path))list.push(path);
    el.value=list.join('\n');}
  else el.value=path;
  readPaths(f,el);update();$('picker').style.display='none';
}
async function stopRun(){await post('/api/stop',{id:active});}
async function savePreset(){
  const name=prompt('预设名','我的配方');if(!name)return;
  const r=await post('/api/presets',{name:name,values:state});
  if(r.error){alert(r.error);return;}
  const d=await get('/api/schema');CUSTOM=d.custom||[];renderPresets();
  alert('已存入 '+(window.PATHS.console_home||'~/.h3-console')+'/presets.json');
}
$('run').onclick=startRun;$('kill').onclick=stopRun;$('save').onclick=savePreset;
$('pkclose').onclick=()=>$('picker').style.display='none';
$('pkup').onclick=()=>{
  const p=window.LASTDIR.split('/');p.pop();p.pop();listBrowse(p.join('/')||'/');};
$('copy').onclick=()=>{
  navigator.clipboard.writeText($('cmd').textContent.replace(/^\$\s?/,''))
    .then(()=>{$('copy').textContent='已复制';
      setTimeout(()=>$('copy').textContent='复制命令',1200);});};
boot();
</script></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8631)
    parser.add_argument("--repo", default=str(REPO))
    args = parser.parse_args()
    repo = Path(args.repo).resolve()
    if not (repo / "h3").exists():
        sys.exit("找不到 %s/h3，先 make" % repo)
    Handler.runner = Runner(repo)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print("h3 console  http://127.0.0.1:%d\n  repo %s\n  data %s"
          % (args.port, repo, CONSOLE_HOME), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
