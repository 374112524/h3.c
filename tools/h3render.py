#!/usr/bin/env python3
"""h3.c 视频生成调用的唯一入口。

为什么要有这个文件：两部片加实验一共 26 个脚本，每个都在手抄同一串 flag
（--layers 45 --use-int8-row-fc2 --vae-bf16 --token-reduction --steps --shift ...），
其中有两个坑：

坑一 · 隐形参数。最要命的那个根本不在命令行上：

    H3_TOKEN_REDUCTION_ATTENTION_ONLY=kv

漏了它，`--token-reduction` 就从"只压 KV"静默变成"全量压缩"——画质和耗时都变，
命令行看起来一模一样，rc 也是 0。26 个脚本手抄，2 个漏了。

坑二 · shift 被手填成常数。两部片都填 `--shift 7`，但官方 profile 是按路由分的
**Ref2VA 12.0 / FL2VA 6.0**（turbo 与 Flex 都按路由分；权重里不带 steps/shift 元数据，必须显式传）。
实测结论也是 shift 12 在细节、1:1 锐度、取景稳定性上更好。
所以这里把 shift 变成**由路由决定**，不再由各脚本自己拍。

本模块负责：
  1. recipe：分辨率/步数/layers/int8/vae-bf16/token-reduction 打包
  2. profile：shift / audio-shift / knots / sampler 跟着 (路由, 步数) 走
  3. 校验：帧数档位、LoRA 是否存在、参考图×帧锚互斥、参考图数量上限
  4. 环境：自己设 H3_FFMPEG/H3_FFPROBE/H3_TOKEN_REDUCTION_*，默认关掉 int8 权重缓存
  5. 可见性：把解析后的 argv + 关键 env 打进日志（隐形参数必须显形）

用法：
    from h3render import run
    run(prompt=seg["prompt"], frames=107, seed=4008, role="ref2va",
        refs=["fox", "tiger"], out="shots/S09.mp4", frames_dir="shots/S09_frames")

    # 768p 交付：一次调用，内部 4 步 480p 草稿 + 2 步 768p 尾
    run(prompt=seg["prompt"], frames=107, seed=4008, role="ref2va",
        refs=["fox", "tiger"], out="shots/S09.mp4", frames_dir="shots/S09_frames",
        width=1344, height=768, recipe="film480-expand")

    # 单帧出图（22 帧里选最佳，只落一张 PNG）
    run(prompt="...", frames=1, seed=1, role="fl2va", out="stills/fox.png",
        recipe="film480-flex-sr", still=True, width=1024, height=1024)
"""
import os, subprocess, sys

H3_DIR = os.path.expanduser("~/h3.c")
H3_BIN = os.path.join(H3_DIR, "h3")
# 2026-11-20 默认底模型：Singularity-sharded（4 步成立的权重；flex6 实测脸更清楚，
# 见 SKILL.md「已知局限」7）。老项目要复现旧片，显式传 model=~/models/MiniMax-H3。
# PDD8 的 recipe 自动覆盖到 stock MiniMax-H3（Singularity 未重测）。
MODEL = os.path.expanduser("~/models/MiniMax-H3-Singularity-sharded")
LORA_DIR = os.path.expanduser("~/models/h3-loras/acceleration/pika_flex")
# Derived-state cache root. Read-only by default (the engine only writes when
# H3_INT8_CACHE_WRITE=1, which build() strips unless H3_ALLOW_INT8_CACHE is set).
# A cache miss is harmless: the engine just re-quantizes in memory.
INT8_CACHE = os.path.expanduser("~/models/h3-cache")
# 二采尾专用：pika turbo 4-step 与 refiner 的融合件，不在 pika 目录。
# 绝对路径会被 os.path.join 原样保留。turbo 权重只在二采尾出现，跑 2 步。
TAIL_LORAS = {
    "fl2va": os.path.expanduser(
        "~/models/h3-loras/refiner/open_regenerate_2k/"
        "pika_turbo_fl2va_plus_regenerate_r16.safetensors"),
    "ref2va": os.path.expanduser(
        "~/models/h3-loras/refiner/open_regenerate_2k/"
        "pika_turbo_ref2va_plus_regenerate_r16.safetensors"),
}
# pika flex 融合件：**只在二采尾 2 步用**（用户 2026-11-20 定稿）。
# 一采 flex6 与 turbo4 直出都走官方非融合件（LORAS 映射）。
# 单文件、不分路由（plus_regenerate 系列）；绝对路径会被 os.path.join 原样保留。
FLEX_FUSED_LORAS = {
    "fl2va": os.path.expanduser(
        "~/models/h3-loras/refiner/open_regenerate_2k/"
        "pika_flex_plus_regenerate_r16.safetensors"),
    "ref2va": os.path.expanduser(
        "~/models/h3-loras/refiner/open_regenerate_2k/"
        "pika_flex_plus_regenerate_r16.safetensors"),
}
# 一次生成内部扩画布：draft-step 结束后由引擎在同一进程里放大 latent，
# 不再 dump/init，也不再跑第二次生成。2D conv 支持 480p -> 768p 的非整数倍。
LATENT_UPSCALER_2D = os.path.expanduser(
    "~/models/h3-loras/upscaler/latent_upscaler/"
    "minimax_h3_latent_upscaler_2d_conv_v1_bf16.safetensors")
PDD_LORA = os.path.expanduser(
    "~/models/h3-loras/acceleration/pdd/pdd_ema.safetensors")
# pi-H3（Lakonik/ComfyUI-piFlow）2/4 步蒸馏适配器，非 DWD 版。
# DWD 版在最后一步直出像素、跳过 VAE 解码器，需要 h3.c 没有的 pixel head，
# 本档只接非 DWD 版（仍走正常 VAE 解码）。FL2VA only（pi-H3 只有 FL2VA 模型）。
# 权重需自行下载到该目录，见 outputs/... 的说明；文件缺失时 resolve() 会报错。
PI_LORA_DIR = os.path.expanduser("~/models/h3-loras/acceleration/pi_h3")
PI_LORAS = {
    2: os.path.join(PI_LORA_DIR, "pi_h3_2step_adapter.safetensors"),
    4: os.path.join(PI_LORA_DIR, "pi_h3_4step_adapter.safetensors"),
}
FFMPEG = "/opt/homebrew/bin/ffmpeg"
FFPROBE = "/opt/homebrew/bin/ffprobe"

# 引擎硬限制（h3.c）：帧数只能 5+17k，且视频解码器要求至少一个 22 帧 chunk
FRAME_CHOICES = (22, 39, 56, 73, 90, 107, 124, 141, 158, 175, 192, 209, 226, 243,
                 260, 277, 294, 311, 328, 345, 362)
# 引擎上限 362，但单段能跑多长由**交付画布**决定，不是由公式决定。
# 768p 扩画布尾段 124 帧是内存硬墙（243 帧旧二采 RSS 塌到 300MB、swap 打满 33GB）；
# 480p/320p 的上限沿用旧单采实测，偏保守（未专测）。
CANVAS_FRAME_LIMITS = (
    (864 * 480, 124, "768p 尾档内存硬墙"),
    (576 * 320, 192, "480p 尾档实测上限"),
    (0,         243, "320p 尾档实测上限"),
)
MAX_REF_IMAGES, MAX_REF_VIDEOS, MAX_REFS = 9, 3, 12
# h3_host.h 的 H3_MAX_PIXELS；--oversize 与 --still 都把它抬到 4 倍（4128768 px）
MAX_PIXELS = 768 * 1344
STILL_MAX_PIXELS = MAX_PIXELS * 4
# 官方 Flex 的 released 时间格（ref2va/manifest.json 里的 sampling.knots）
FLEX_KNOTS = "1000,750,500,250,100,40,0"

# role -> steps -> 权重文件名。LoRA 与步数是配对的，配错不报错、只会静默变差。
# 2026-11-02 之后 8step_hd 那对已删除，6/8 步只剩官方 Flex（见下方 flex6 recipe）。
LORAS = {
    # 2 步只属于二采尾：turbo 4-step ＋ refiner 融合件，拿去跑全步数会换镜头。
    # 4 步那一对只留给 legacy-shift7 复现旧片，新片别用；生产档一律 6 步 flex。
    "ref2va": {2: TAIL_LORAS["ref2va"],
               4: "pika_h3_flex_turbo_4step_ref2va_lite_r32.safetensors",
               6: "pika_h3_flex_ref2va_comfy_bf16.safetensors"},
    "fl2va":  {2: TAIL_LORAS["fl2va"],
               4: "pika_h3_flex_turbo_4step_fl2va_lite_r32.safetensors",
               6: "pika_h3_flex_fl2va_comfy_bf16.safetensors"},
}

# (路由, 步数) -> 官方 profile。shift 不再由调用方手填。
PROFILES = {
    ("ref2va", 4): dict(shift=12.0, audio_shift=3.0, sampler=None, knots=None),
    ("fl2va",  4): dict(shift=6.0,  audio_shift=3.0, sampler=None, knots=None),
    # 二采尾：2 步只跑尾部网格 500,125,0，确定性 euler，shift 沿用 12。
    ("ref2va", 2): dict(shift=12.0, audio_shift=3.0, sampler="euler", knots="500,125,0"),
    ("fl2va",  2): dict(shift=12.0, audio_shift=3.0, sampler="euler", knots="500,125,0"),
    # pi-H3 蒸馏适配器（FL2VA）。调度来自 pi-Flow：raw_t = linspace(max_raw_t,
    # (max_raw_t-min_raw_t)*0.6/(steps-1+0.6), steps)，max_raw_t 2步=0.93 /
    # 4步=0.96；pi-Flow 的 warp_t(raw) 与 h3.c 的 shift 公式同构，故 raw_t*1000
    # 就是 knot。shift 12/3、sampler euler 取自 pi-H3 工作流 ModelSamplingMiniMaxH3。
    ("fl2va-pi", 2): dict(shift=12.0, audio_shift=3.0, sampler="euler",
                          knots="930,348.75,0"),
    ("fl2va-pi", 4): dict(shift=12.0, audio_shift=3.0, sampler="euler",
                          knots="960,693.333,426.667,160,0"),
    # Flex 是 post-trained 六步模型，必须在它自己的格子上采样：
    # 通用六步 Euler 同步步数**不等价**（旧建议"不要带 knots"已作废，那是把他们的格
    # 子跑在没人训练过的确定性 Euler 上得出的）。
    # Flex 六步：两条路由的 video shift **都是 12.0**。出处是官方
    # Pika-Labs/Pika-H3-Flex 的 fl2va/manifest.json 与 ref2va/manifest.json，
    # 两者 sampling 都是 knots 1000,750,500,250,100,40,0 / video_shift 12.0 /
    # audio_shift 3.0 / method renoise。
    # 「fl2va 6 / ref2va 12」是 Turbo LoRA（2/4/8 步）的 profile，别套到 Flex。
    ("ref2va", 6): dict(shift=12.0, audio_shift=3.0, sampler="renoise", knots=FLEX_KNOTS),
    ("fl2va",  6): dict(shift=12.0, audio_shift=3.0, sampler="renoise", knots=FLEX_KNOTS),
    # PDD8 是 32 个 fine interval 的 8 块并行解码头，必须跑 uniform-in-t 的
    # 8 步 Euler 网格；它不是 Flex 的 post-trained 六步配方。
    ("ref2va-pdd", 8): dict(shift=12.0, audio_shift=3.0, sampler="euler", knots=None),
}

RECIPES = {
    # 生产档统一：pika flex 六步；除 --vae-bf16 外，其余加速一律关。
    # film480-mix 是 480p 直出；film480-expand 是 768p 交付的一次生成扩画布。
    "film480":         dict(steps=6, layers=50, int8_row_fc2=False, vae_bf16=True, tok=None),
    "film480-flex":    dict(steps=6, layers=50, int8_row_fc2=False, vae_bf16=True, tok=None),
    # 二采尾：pika turbo 4-step 与 refiner 融合，只跑 2 步。
    # tok="full" 会加 --token-reduction 并 pop 掉 kv 变量（全量压缩）；
    # layers 45 ＋ int8 单尺度 FC2 也只在这一档开，生产档保持全关。
    "twopass-tail":    dict(steps=2, layers=45, int8_row_fc2=True, vae_bf16=True, tok="full"),
    # ── 2026-11-20 默认配方（Singularity-sharded 底模型）────────────────
    # "混合"= token reduction（4:30 合并窗口）＋ Sol-Attn 稀疏（tau 用引擎
    # 默认 1.3）：--token-reduction 是总开关，H3_TOKEN_REDUCTION_STEPS 是
    # 步窗口，--sparse-start 是稀疏起始步（0-based）。TR active 的 block
    # 稀疏自动跳过，二者在 block 维度天然互补（h3_dit.c 判定）。
    "film480-mix":     dict(steps=6, layers=50, int8_row_fc2=False, vae_bf16=True,
                           tok="full", tr_steps="3:6", sparse_start=3),
    # 现行 A 路线：一次 h3 调用，前 4 步在 480p 草稿画布，后 2 步在交付画布。
    # 引擎在同一进程里做 2D latent lift；没有 draft.bin / init_latent / 第二次生成。
    "film480-expand":  dict(steps=6, layers=50, int8_row_fc2=False, vae_bf16=True,
                           tok="full", tr_steps="4:6", sparse_start=4,
                           draft_steps=4,
                           latent_upscaler=LATENT_UPSCALER_2D, draft_sharpness=1),
    # 质量优先的同一路线：PDD8 前 6 步草稿、后 2 步交付画布。
    "pdd8-expand":     dict(steps=8, layers=50, int8_row_fc2=False, vae_bf16=True,
                           tok="full", tr_steps="6:8", sparse_start=6,
                           draft_steps=6,
                           latent_upscaler=LATENT_UPSCALER_2D, draft_sharpness=1,
                           lora=PDD_LORA, profile=("ref2va-pdd", 8),
                           model=os.path.expanduser("~/models/MiniMax-H3")),
    # 旧二采尾：仅复现旧片，新片不使用。
    "twopass-tail":    dict(steps=2, layers=45, int8_row_fc2=True, vae_bf16=True, tok="full"),
    "twopass-tail-flex": dict(steps=2, layers=50, int8_row_fc2=True, vae_bf16=True,
                           tok="full", sparse_start=0, lora="flex_fused"),
    # 超分路线一采 768p turbo4 直出（官方 lite_r32 非融合件），后 2 步
    # TR＋稀疏混合；不 lift、不尾档。
    "turbo4-mix":      dict(steps=4, layers=50, int8_row_fc2=False, vae_bf16=True,
                           tok="full", tr_steps="2:4", sparse_start=2),
    # pi-H3（Lakonik/ComfyUI-piFlow）蒸馏适配器，非 DWD 版，FL2VA only。
    # 单趟全步：不 lift、不尾档、不 TR；pi-Flow 调度由 profile 的 knots 给出，
    # shift 12/3 + euler 取自官方工作流。权重走 PI_LORAS 绝对路径。
    # 注意：150 个 DiT LoRA 会全部合并；另外 57 个 full tensor（adaln/norm/
    # output heads）因 pi-H3 的 8 维时间嵌入与 h3.c 底模型的 2688 维不兼容而未应用，
    # 所以这是调度＋LoRA 子集的部分接入，不等价于官方 pi-H3。
    # DWD 版（末步直出像素跳 VAE）需要 h3.c 没有的 pixel head，未接。
    "pi-2step":        dict(steps=2, layers=50, int8_row_fc2=False, vae_bf16=True,
                            tok=None, lora=PI_LORAS[2], profile=("fl2va-pi", 2),
                            allow_partial_knots=True),
    "pi-4step":        dict(steps=4, layers=50, int8_row_fc2=False, vae_bf16=True,
                            tok=None, lora=PI_LORAS[4], profile=("fl2va-pi", 4),
                            allow_partial_knots=True),
    # 超分路线与 --still 出图的默认档；配置与 film480 相同（六步、不压 token）。
    # 该路线不 lift、不尾档、不 --dump-latent；成片后另走 VTFrameProcessor HQ 4x。
    "film480-flex-sr": dict(steps=6, layers=50, int8_row_fc2=False, vae_bf16=True, tok=None),
    # 历史生产档：shift 手填 7、layers 45、int8 FC2 开 —— 两部已交付的片子是这么跑的。
    # 留着只为了复现，新片别用。
    "legacy-shift7": dict(steps=4, layers=45, int8_row_fc2=True, vae_bf16=True,
                          tok="kv", force_shift=7.0, force_audio_shift=3.0),
    # 全保真对照档：F32 VAE、不压 token。只在做 A/B 时用，不是生产路径。
    "film480-reference": dict(steps=6, layers=50, int8_row_fc2=False, vae_bf16=False,
                              tok=None),
    # 刻意做 token 压缩对照时用（全量压缩）
    "film480-fulltok": dict(steps=6, layers=50, int8_row_fc2=False, vae_bf16=True,
                            tok="full"),
    # 四步 turbo 档：给 Singularity 这类**只在 4 步成立**的权重留的入口。
    # 官方 lite_r32 四步权重也走这一档；shift 由 PROFILES 按路由给（ref2va 12 / fl2va 6）。
    # ⚠️ 六步 flex 权重不要配这一档，反之亦然——权重与步数是配对的，配错不报错只会静默变差。
    "turbo4":          dict(steps=4, layers=50, int8_row_fc2=False, vae_bf16=True, tok=None),
}

# 三个开关的实测依据（决定上面的默认值）：
#
#   --vae-bf16   默认开。这是**确定性**测量，所以数字可信：同 latent 进解码器，
#                256^2/512^2/1280x704 三个形状 PSNR 44.16 / 44.56 / 44.89 dB，
#                最差单帧 43.0 dB，abs-max 0.057，t=12 多块解码 min 42.97 dB（无时间闪烁）。
#                代价为零：还快 2.6~3.9x、Metal live 从 9.45 GiB 降到 4.75 GiB。
#
#   --use-int8-row-fc2  默认关。两个原因：
#                ① 收益只有 −4.1%（480p×56f turbo8 实测 137.2s vs 143.0s），不值钱；
#                ② 唯一的质量数据是 PSNR 23.67 / SSIM 0.846 —— 但那是**两次采样轨迹的
#                   差异度**，扩散是混沌的，换 seed 也能测出同量级的低分。
#                   它证明"输出不一样"，**证明不了"更差"**。所以这个开关的质量影响
#                   目前是**未知**，不是"无差异"。
#                要真测，得用确定性口径：同 seed 同 prompt，只换这个开关，
#                比 --dump-latent 出来的 latent 张量误差（或直接比 FC2 输出），
#                而不是比最终像素。
#                另外 pika 的 LoRA 是合并进 FC2 权重的，FC2 再走 int8 单尺度量化，
#                两者叠加的风险没有理由用 4% 去换。
#                唯一例外是旧二采尾（twopass-tail，仅复现旧片）：它只跑 2 步、
#                且用的是 turbo＋refiner 融合件，按项目定案开。
#
#   --layers     默认 50（全 50 个 DiT block）。45 档实测省 11.8%，
#                但 pika 权重是合并进各 block 适配器的，抽掉 block 等于抽掉一部分
#                LoRA 的作用面 —— 挂 LoRA 时不要默认降层。


def _fail(msg):
    raise SystemExit(f"[h3render] {msg}")


def resolve(role, recipe):
    """步数由 recipe 决定，不让调用方各填一份 —— 否则 profile 会跟权重错开。"""
    r = RECIPES.get(recipe)
    if r is None:
        _fail(f"未知 recipe {recipe!r}，可选 {list(RECIPES)}")
    if role not in LORAS:
        _fail(f"role 只能是 {list(LORAS)}")
    steps = r["steps"]
    # recipe 可自带绝对路径 LoRA（pi-H3 等不在 pika 目录的适配器）：
    # 跳过 LORAS 查表，直接校验该绝对路径存在。
    lora_override = r.get("lora")
    if isinstance(lora_override, str) and os.path.isabs(lora_override):
        fname = lora_override
        if not os.path.exists(fname):
            _fail(f"权重不在盘上：{fname}（按 recipe 指定的绝对路径）")
    else:
        if steps not in LORAS[role]:
            _fail(f"{role} 没有 {steps} 步权重，可选 {sorted(LORAS[role])}")
        fname = LORAS[role][steps]
        if not os.path.exists(os.path.join(LORA_DIR, fname)):
            _fail(f"权重不在盘上：{fname}（8step_hd 那对已于 2026-11-02 删除）")
    # pi-H3 用 role 后缀区分调度（fl2va-pi），recipe 显式给出 profile key。
    prof_key = r.get("profile", (role, steps))
    prof = PROFILES.get(prof_key, {})
    shift = r.get("force_shift", prof.get("shift", 12.0))
    audio = r.get("force_audio_shift", prof.get("audio_shift", 3.0))
    return r, fname, shift, audio, prof


def build(prompt, frames, seed, role, out, recipe=None,
          refs=(), silent_video_refs=(), first_frame=None, last_frame=None,
          frames_dir=None,
          lora_scale=1.0, ref_strength=1.0, ref_weights=(), cond_aug=0.999,
          model=None, width=864, height=480,
          extra=(), audio=None, video_ref=None, shift=None, sampler=None, knots=None,
          still=False, oversize=False,
          draft_steps=None, draft_width=None, draft_height=None,
          latent_upscaler=None, draft_sharpness=None,
          dump_latent=None, init_latent=None, audio_frozen=False):
    """返回 (argv, env)。校验不过直接 SystemExit，不留到引擎里报一样的错。

    recipe：缺省按用途分流——768p 视频用 film480-expand（flex6，前 4 步
           480p 草稿、后 2 步交付画布，内部 2D lift），480p 及以下用 film480-mix，
           still 用 film480-flex-sr（六步、不压 token，画质优先）。显式传入则覆盖。
    silent_video_refs：无声参考视频列表（--ref-silent-video），段间续接用
           上一段末尾 5 帧；输出顺序在 refs 之前（视频坐第一位主导构图）。
    still：单帧出图。**资产默认走直生图 image mode：frames=1**（`--still --frames 1`，
           DiT 跑单个 latent token，1024² flex6 实测整跑 ≈1 分钟，22 帧路径的 1/4~1/3.7）；
           只吃图参考，视频/音频参考被拒。frames=22 走旧 22 帧视频口径仍档
           （联合去噪后按客观分选一帧，仅视频口径对照用）。输出必须是图片路径，
           且与 draft-step／逐帧 PPM 互斥。
    oversize：放开 768p 画布上限到 4 倍（覆盖 1080p / 2K）；still 会自动放开。
    draft_steps / draft_width / draft_height / latent_upscaler：一次生成内部扩画布。
           缺省从 recipe 取；draft 画布缺省由 draft_canvas() 推导。draft_steps=0
           显式关闭。引擎在同一进程里跑草稿步、2D lift、尾步，不产生中间 latent。
    dump_latent / init_latent / audio_frozen：旧二采复现参数，新片不要用；
           draft-step 与 init_latent 互斥。
    """
    if recipe is None:
        if still:
            recipe = "film480-flex-sr"
        elif width * height > 864 * 480:
            recipe = "film480-expand"
        else:
            recipe = "film480-mix"
    if still:
        if os.path.splitext(out)[1].lower() not in (".png", ".jpg", ".jpeg"):
            _fail(f"--still 输出应为图片路径（.png），收到 {out!r}")
        if frames_dir:
            _fail("--still 会忽略 --frames-dir；要逐帧 PPM 就别用 still")
        if dump_latent or init_latent or audio_frozen:
            _fail("--still 不做旧二采：--dump-latent/--init-latent/--audio-frozen 不可同用")
        if draft_steps not in (None, 0) or draft_width or draft_height or latent_upscaler:
            _fail("--still 不做 draft-step 扩画布；资产直生图只吃图片参考")
        if frames not in (1, 22):
            _fail(f"still 帧数 {frames} 不合法：1 = 直生图（image mode，资产默认档），"
                  f"22 = 22 帧视频口径仍档（旧路径）；>22 只多烧 DiT 不改交付，不开放")
        if frames == 1 and (silent_video_refs or video_ref or audio):
            _fail("直生图（--still --frames 1）只吃图参考："
                  "视频/音频参考请走视频路径（不用 still）")
    if audio_frozen and not init_latent:
        _fail("--audio-frozen 只在二采（init_latent）时有意义；"
              "二采现在默认冻结，无需显式传")
    if init_latent and not os.path.exists(init_latent):
        _fail(f"二采 latent 不在盘上：{init_latent}")
    if recipe == "twopass-tail" and not init_latent:
        _fail("twopass-tail 是二采尾：必须给 init_latent（lift 后的 dump）；"
              "音频冻结已是引擎默认，无需再传 audio_frozen")
    if not still and frames not in FRAME_CHOICES:
        _fail(f"帧数 {frames} 不合法，只能 {FRAME_CHOICES}（5+17k 且 ≥22）")
    canvas_frames, canvas_why = next(
        (limit, why) for pixels, limit, why in CANVAS_FRAME_LIMITS
        if width * height > pixels)
    if frames > canvas_frames:
        if frames <= 362 and width * height <= 576 * 320:
            print(f"[h3render] 警告：{frames} 帧超出 {canvas_frames} 帧的"
                  f"{canvas_why}（320p 及以下未专测），先小样验证", file=sys.stderr)
        else:
            _fail(f"画布 {width}x{height} 的单段上限是 {canvas_frames} 帧"
                  f"（{canvas_why}），收到 {frames}；降画布或降帧")
    limit = STILL_MAX_PIXELS if (still or oversize) else MAX_PIXELS
    if width * height > limit:
        _fail(f"画布 {width}x{height} = {width * height} px 超过上限 {limit}"
              + ("；要更大用 oversize=True（或 still=True）" if limit == MAX_PIXELS
                 else "（4x768p 已是硬上限）"))
    r, fname, r_shift, r_audio, prof = resolve(role, recipe)
    use_model = model or r.get("model") or MODEL
    draft = resolve_draft(r, width, height, draft_steps, draft_width,
                          draft_height, latent_upscaler, draft_sharpness)
    if draft and init_latent:
        _fail("draft-step 扩画布与 --init-latent 互斥；新片只跑一次生成")
    # recipe 显式指定 LoRA 来源：flex 融合件与 pi-H3 适配器都不在 pika 目录
    # （绝对路径，os.path.join 原样保留）；其余档走 LORAS[role][steps] 映射。
    if r.get("lora") == "flex_fused":
        fname = FLEX_FUSED_LORAS[role]
    elif isinstance(r.get("lora"), str) and os.path.isabs(r["lora"]):
        fname = r["lora"]
    # 调用方可以覆盖，但默认来自 (路由, 步数) 的官方 profile
    use_shift = shift if shift is not None else r_shift
    use_sampler = sampler if sampler is not None else prof.get("sampler")
    use_knots = knots if knots is not None else prof.get("knots")

    # 引擎硬约束：参考与帧锚互斥（full references cannot be combined with frame anchors）
    if (refs or silent_video_refs) and (first_frame or last_frame):
        _fail(f"{len(refs) + len(silent_video_refs)} 个参考与 --first-frame/--last-frame "
              f"互斥；要续接就别挂参考（锚帧本身已带身份与场景）")
    if len(refs) > MAX_REF_IMAGES:
        _fail(f"参考图 {len(refs)} 张 > 上限 {MAX_REF_IMAGES}")
    if len(silent_video_refs) > MAX_REF_VIDEOS:
        _fail(f"无声参考视频 {len(silent_video_refs)} 条 > 上限 {MAX_REF_VIDEOS}")
    if len(refs) + len(silent_video_refs) + (1 if audio else 0) > MAX_REFS:
        _fail(f"ordered 参考总数 {len(refs) + len(silent_video_refs)} > 上限 {MAX_REFS}")
    for p in silent_video_refs:
        if not os.path.exists(p):
            _fail(f"无声参考视频不在盘上：{p}")

    cmd = [H3_BIN, "-d", use_model, "-p", prompt,
           "--width", str(width), "--height", str(height), "--frames", str(frames),
           "--steps", str(r["steps"]), "--shift", str(use_shift),
           "--audio-shift", str(r_audio),
           "--layers", str(r["layers"]),
           "--lora", os.path.join(LORA_DIR, fname), "--lora-scale", str(lora_scale),
           "--seed", str(seed)]
    if use_sampler:
        cmd += ["--sampler", use_sampler]
    if use_knots:
        cmd += ["--knots", use_knots]
    if r["int8_row_fc2"]:
        cmd += ["--use-int8-row-fc2"]
    if r["vae_bf16"]:
        cmd += ["--vae-bf16"]
    else:
        cmd += ["--vae-f32"]
    if r.get("tok"):
        cmd += ["--token-reduction"]
    if r.get("sparse_start") is not None:
        # Sol-Attn 稀疏路由；tau 不传 = 引擎默认 1.3（模型属性，别乱动）。
        cmd += ["--attention", "sol", "--sparse-start", str(r["sparse_start"])]
    # 无声参考视频坐第一位（接缝主导），锚点图随后。
    for p in silent_video_refs:
        cmd += ["--ref-silent-video", p]
    for p in refs:
        cmd += ["--ref-image", p]
    for index, weight in enumerate(ref_weights, 1):
        if weight is not None:
            cmd += ["--ref-weight", f"{index}:{weight:g}"]
    if ref_strength != 1.0:
        cmd += ["--ref-strength", str(ref_strength)]
    if cond_aug != 0.999:
        cmd += ["--cond-aug", str(cond_aug)]
    if first_frame:
        cmd += ["--first-frame", first_frame]
    if last_frame:
        cmd += ["--last-frame", last_frame]
    if audio:
        cmd += ["--ref-audio", audio]
    if video_ref:
        cmd += ["--ref-video", video_ref]
    if frames_dir:
        cmd += ["--frames-dir", frames_dir]
    if still:
        cmd += ["--still"]
    if oversize:
        cmd += ["--oversize"]
    if draft:
        cmd += ["--draft-steps", str(draft["steps"]),
                "--draft-width", str(draft["width"]),
                "--draft-height", str(draft["height"]),
                "--draft-sharpness", str(draft["sharpness"]),
                "--latent-upscaler", draft["upscaler"]]
    if dump_latent:
        cmd += ["--dump-latent", dump_latent]
    if init_latent:
        cmd += ["--init-latent", init_latent]
    if audio_frozen:
        cmd += ["--audio-frozen"]
    cmd += list(extra) + ["-o", out]

    env = dict(os.environ)
    env["PATH"] = "/opt/homebrew/bin:" + env["PATH"]
    env["H3_FFMPEG"], env["H3_FFPROBE"] = FFMPEG, FFPROBE
    if r["tok"] == "kv":
        env["H3_TOKEN_REDUCTION_ATTENTION_ONLY"] = "kv"
    else:
        env.pop("H3_TOKEN_REDUCTION_ATTENTION_ONLY", None)
    if r.get("tr_steps"):
        # TR 步窗口（0-based，半开区间）：如 "3:6" = 6 步里只压后 3 步。
        env["H3_TOKEN_REDUCTION_STEPS"] = r["tr_steps"]
    else:
        env.pop("H3_TOKEN_REDUCTION_STEPS", None)
    if r.get("allow_partial_knots"):
        # pi-H3 的 pi-Flow 网格从 max_raw_t (930/960) 起步，不是纯噪声 1000；
        # 显式豁免 h3.c 的「<1000 需 --init-latent」续接守卫。
        env["H3_KNOT_ALLOW_PARTIAL"] = "1"
    else:
        env.pop("H3_KNOT_ALLOW_PARTIAL", None)
    # Default the read-only derived-state cache to INT8_CACHE. This mirrors the
    # user's .zshrc but also applies to non-interactive callers (the agent shell
    # does not source .zshrc, so it used to miss every time). H3_INT8_CACHE=<dir>
    # only reads; the engine writes only with H3_INT8_CACHE_WRITE=1, which we
    # strip unless the caller explicitly opts in via H3_ALLOW_INT8_CACHE.
    # Set H3_INT8_CACHE="" in the caller's env to disable the default.
    if "H3_INT8_CACHE" not in env:
        env["H3_INT8_CACHE"] = INT8_CACHE
    if not env.get("H3_ALLOW_INT8_CACHE"):
        env.pop("H3_INT8_CACHE_WRITE", None)
    return cmd, env


def show(cmd, env, out=None):
    """把解析结果打出来 —— 隐形 env 必须显形，否则复现时没人知道跑的是哪档。"""
    toks = env.get("H3_TOKEN_REDUCTION_ATTENTION_ONLY")
    steps = env.get("H3_TOKEN_REDUCTION_STEPS")
    i = cmd.index("-p")
    printable = [c if k != i + 1 else "<prompt>" for k, c in enumerate(cmd)]
    print("  argv: " + " ".join(printable))
    print(f"  env : TOKEN_REDUCTION_ATTENTION_ONLY={toks or '(未设=全量压缩)'}  "
          f"TR_STEPS={steps or '(未设=全步)'}  "
          f"int8缓存={'开' if env.get('H3_INT8_CACHE') else '关'}"
          + (f"  -> {out}" if out else ""))


# ---------------------------------------------------------------- 成本估算
#
# 为什么是"锚点 + 线性缩放"而不是拟合公式：本机实测点太少（而且缓存冷热差别很大，
# 同一配置能差 40%），拟合出来的截距是负数，看着精确其实胡说。这里给一个**你自己
# 校准**的入口：拿项目里已经跑过的一段当锚，按 像素 × 帧数 × 步数 线性缩放。
#
# 默认锚点取自 768p 六步实测（1344×768 / 73 帧 / 6 步 / 1 张图 ≈ 438 s）。
# 误差量级 ±30%——够用来判"要不要减段数"，不够用来报交付工时。
ANCHOR = dict(seconds=438.0, width=1344, height=768, frames=73, steps=6)
# 每多挂 1 张参考图 +21%（73 帧 768p 实测 438 → 530 → 628 s）
REF_STEP = 0.21
# 装配（混音＋拼接＋封装）与超分的固定开销，分钟
ASSEMBLY_MIN = 12.0
SR_MIN_PER_SEG = 1.6


def draft_canvas(width, height):
    """交付画布 → draft-step 草稿画布。

    2026-11-20 用户定：>480p 交付档的草稿短边固定 480（画布越大构图越好），
    即竖版 768×1344 → 480×864、横版 1344×768 → 864×480。2D latent upscaler
    在同一进程里放大到交付画布，不再写 dump/init。320p/480p 交付档沿用实测的
    224 高度下限（416×224 / 448×256）。
    """
    if height <= 320:
        return 416, 224
    if height <= 480:
        return 448, 256
    short = 480
    if width >= height:                # 横版：短边是高
        long = -(-(width * short // height) // 32) * 32
        return long, short
    long = -(-(height * short // width) // 32) * 32   # 竖版：短边是宽
    return short, long


def resolve_draft(r, width, height, draft_steps=None, draft_width=None,
                  draft_height=None, latent_upscaler=None, draft_sharpness=None):
    """Return the validated one-invocation draft-step plan, or None."""
    steps = r["steps"]
    if draft_steps is None:
        draft_steps = r.get("draft_steps", 0)
    if draft_steps == 0:
        if draft_width or draft_height or latent_upscaler:
            _fail("draft 画布和 upscaler 需要 draft_steps > 0")
        return None
    if draft_steps < 0 or draft_steps >= steps:
        _fail(f"draft_steps 必须在 0..{steps - 1}；收到 {draft_steps}")
    if bool(draft_width) != bool(draft_height):
        _fail("--draft-width 和 --draft-height 必须一起给")
    if draft_width is None:
        dw, dh = draft_canvas(width, height)
    else:
        dw, dh = int(draft_width), int(draft_height)
    if dw <= 0 or dh <= 0 or dw % 32 or dh % 32:
        _fail(f"draft 画布 {dw}x{dh} 必须是正的 32 倍数")
    if dw >= width or dh >= height:
        _fail(f"draft 画布 {dw}x{dh} 必须小于交付画布 {width}x{height}")
    upscaler = latent_upscaler or r.get("latent_upscaler") or LATENT_UPSCALER_2D
    if not os.path.exists(upscaler):
        _fail(f"latent upscaler 不在盘上：{upscaler}")
    sharp = draft_sharpness if draft_sharpness is not None else r.get("draft_sharpness", 1)
    if sharp < 1 or sharp > 6:
        _fail(f"draft_sharpness 必须在 1..6；收到 {sharp}")
    return dict(steps=int(draft_steps), width=dw, height=dh,
                upscaler=upscaler, sharpness=int(sharp))


def estimate(frames, segments, recipe="film480-expand", width=None, height=None,
             refs=1, sr=False, retry=None, anchor=None, draft_steps=None):
    """返回 (明细行, 总计分钟)。明细行是 [(项, 分钟)]，可直接打印。"""
    r = RECIPES.get(recipe)
    if r is None:
        _fail(f"未知 recipe {recipe!r}，可选 {list(RECIPES)}")
    a = dict(ANCHOR, **(anchor or {}))
    w = width or 864
    h = height or 480
    draft = resolve_draft(r, w, h, draft_steps=draft_steps)

    def seg_min(cw, ch, st, n_ref):
        scale = (cw * ch * frames * st) / (a["width"] * a["height"] * a["frames"] * a["steps"])
        return a["seconds"] * scale / 60.0 * (1 + REF_STEP * max(0, n_ref - 1))

    rows = []
    if draft:
        rows.append((f"草稿步 {draft['width']}×{draft['height']} / {draft['steps']} 步",
                     seg_min(draft["width"], draft["height"], draft["steps"], refs)))
        rows.append((f"交付尾步 {w}×{h} / {r['steps'] - draft['steps']} 步",
                     seg_min(w, h, r["steps"] - draft["steps"], refs)))
    else:
        rows.append((f"单次生成 {w}×{h} / {r['steps']} 步",
                     seg_min(w, h, r["steps"], refs)))
    per_seg = sum(m for _, m in rows)
    rate = retry if retry is not None else 1.5
    total = per_seg * segments * rate + ASSEMBLY_MIN + (SR_MIN_PER_SEG * segments if sr else 0)
    rows.append((f"×{segments} 段 × 重抽率 {rate}", per_seg * segments * rate))
    if sr:
        rows.append((f"超分（{SR_MIN_PER_SEG} min/段）", SR_MIN_PER_SEG * segments))
    rows.append(("装配（混音＋拼接＋封装）", ASSEMBLY_MIN))
    return rows, total


def show_estimate(frames, segments, recipe="film480-expand", **kw):
    rows, total = estimate(frames, segments, recipe, **kw)
    r = RECIPES[recipe]
    w = kw.get("width") or 864
    h = kw.get("height") or 480
    print(f"估算：{w}×{h} / {frames} 帧 / {recipe}（{r['steps']} 步）"
          f" / {segments} 段 / 参考图 {kw.get('refs', 1)} 张")
    for name, m in rows:
        print(f"  {name:24} {m:8.1f} min")
    print(f"  {'总计':24} {total:8.1f} min ≈ {total/60:.1f} h")
    eff = dict(ANCHOR, **(kw.get("anchor") or {}))
    print(f"\n  锚点 {eff['width']}×{eff['height']}/{eff['frames']} 帧/"
          f"{eff['steps']} 步 ≈ {eff['seconds']:.0f}s；误差量级 ±30%。"
          "\n  项目里已跑过一段的话，用 --anchor-seconds 等参数换成本项目实测，估算会准得多。")


def run(prompt, frames, seed, role, out, frames_dir=None, quiet=False, **kw):
    cmd, env = build(prompt, frames, seed, role, out, frames_dir=frames_dir, **kw)
    if not quiet:
        show(cmd, env, out)
    log = os.path.splitext(out)[0] + ".log"
    os.makedirs(os.path.dirname(os.path.abspath(log)), exist_ok=True)
    with open(log, "w") as f:
        f.write(" ".join(cmd) + "\n")
        f.write(f"H3_TOKEN_REDUCTION_ATTENTION_ONLY="
                f"{env.get('H3_TOKEN_REDUCTION_ATTENTION_ONLY', '')}\n")
        f.write(f"H3_TOKEN_REDUCTION_STEPS="
                f"{env.get('H3_TOKEN_REDUCTION_STEPS', '')}\n")
    with open(log, "a") as f:
        return subprocess.run(cmd, cwd=H3_DIR, env=env, stdout=f, stderr=subprocess.STDOUT)


def _argv(name, default=None, cast=str):
    if name in sys.argv:
        i = sys.argv.index(name)
        if i + 1 < len(sys.argv):
            return cast(sys.argv[i + 1])
    return default


if __name__ == "__main__":
    if "--two-pass" in sys.argv:
        _fail("--two-pass 已停用；768p 交付请用 --recipe film480-expand")
    if "--estimate" in sys.argv:
        canvas = _argv("--canvas", "864x480")
        w, _, h = canvas.partition("x")
        anchor = {}
        for key, flag in (("seconds", "--anchor-seconds"), ("width", "--anchor-width"),
                          ("height", "--anchor-height"), ("frames", "--anchor-frames"),
                          ("steps", "--anchor-steps")):
            v = _argv(flag)
            if v is not None:
                anchor[key] = float(v) if key == "seconds" else int(v)
        show_estimate(
            frames=_argv("--frames", 124, int),
            segments=_argv("--segments", 1, int),
            recipe=_argv("--recipe", "film480-expand"),
            width=int(w), height=int(h),
            refs=_argv("--refs", 1, int),
            draft_steps=(int(_argv("--draft-steps")) if _argv("--draft-steps") else None),
            sr="--sr" in sys.argv,
            retry=(float(_argv("--retry")) if _argv("--retry") else None),
            anchor=anchor or None,
        )
        sys.exit(0)

    if "--list" in sys.argv or len(sys.argv) == 1:
        for k, v in RECIPES.items():
            print(f"{k:16} steps={v['steps']} layers={v['layers']} "
                  f"int8={v['int8_row_fc2']} vae_bf16={v['vae_bf16']} tok={v['tok']}"
                  + (f" force_shift={v['force_shift']}" if "force_shift" in v else ""))
        print(f"\n帧数档位: {FRAME_CHOICES}")
        print(f"画布上限: {MAX_PIXELS} px（oversize=True / still=True 抬到 {STILL_MAX_PIXELS}）")
        print("单帧出图（直生图）: build(..., still=True, out='x.png', frames=1)"
              " —— --still --frames 1，单 latent token，资产默认档")
        print("单帧出图（旧 22 帧仍档）: 同上 frames=22 —— 联合去噪后选最佳帧，仅对照用")
        print("still 默认 recipe: film480-flex-sr（六步、不压 token）")
        print("768p 交付: film480-expand（flex6，4 步草稿 + 2 步交付尾，TR/Sol 4:6）"
              "  pdd8-expand（PDD8，6 步草稿 + 2 步交付尾，TR/Sol 6:8）")
        print("480p 直出: film480-mix（flex6 + 后 3 步 TR＋稀疏）"
              "  超分一采: turbo4-mix（4 步 + 后 2 步混合）")
        print("旧片复现: twopass-tail / twopass-tail-flex（需要 init_latent；新片不使用）")
        print("\nshift 由 (路由, 步数) 的官方 profile 决定：")
        for (role, steps), p in sorted(PROFILES.items()):
            print(f"  {role:7} {steps}步 -> shift {p['shift']}, audio {p['audio_shift']}, "
                  f"sampler {p['sampler'] or 'euler'}, knots {p['knots'] or '无'}")
        print("\n权重：")
        for role, m in LORAS.items():
            for steps, f in sorted(m.items()):
                print(f"  {'在盘' if os.path.exists(os.path.join(LORA_DIR, f)) else '缺失'} "
                      f"{role:7} {steps}步  {f}")
        sys.exit(0)
    role = "ref2va" if "ref2va" in sys.argv else "fl2va"
    rec = "film480-flex" if "flex" in sys.argv else "film480"
    cmd, env = build("test", 56, 1, role, "/tmp/x.mp4", recipe=rec)
    show(cmd, env)
