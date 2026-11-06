#!/usr/bin/env python3
"""h3.c 视频生成调用的唯一入口。

为什么要有这个文件：两部片加实验一共 26 个脚本，每个都在手抄同一串 flag
（--layers 45 --use-int8-row-fc2 --vae-bf16 --token-reduction --steps --shift ...），
其中有两个坑：

坑一 · 隐形参数。最要命的那个根本不在命令行上：

    H3_TOKEN_REDUCTION_ATTENTION_ONLY=kv

漏了它，`--token-reduction` 就从"只压 KV"静默变成"全量压缩"——画质和耗时都变，
命令行看起来一模一样，rc 也是 0。26 个脚本手抄，2 个漏了。

坑二 · shift 被手填成常数。两部片都填 `--shift 7`，但官方 profile 是
**Ref2VA 12.0 / FL2VA 6.0**（4 步 lite 权重里不带 steps/shift 元数据，必须显式传）。
实测结论也是 shift 12 在细节、1:1 锐度、取景稳定性上更好。
所以这里把 shift 变成**由路由决定**，不再由各脚本自己拍。

本模块负责：
  1. recipe：分辨率/步数/layers/int8/vae-bf16/token-reduction 打包
  2. profile：shift / audio-shift / knots / sampler 跟着 (路由, 步数) 走
  3. 校验：帧数档位、LoRA 是否存在、参考图×帧锚互斥、参考图数量上限
  4. 环境：自己设 H3_FFMPEG/H3_FFPROBE/H3_TOKEN_REDUCTION_*，默认关掉 int8 权重缓存
  5. 可见性：把解析后的 argv + 关键 env 打进日志（隐形参数必须显形）

用法：
    from h3render import render
    render(prompt=seg["prompt"], frames=107, seed=4008, role="ref2va",
           refs=["fox", "tiger"], out="shots/S09.mp4", frames_dir="shots/S09_frames")
"""
import os, subprocess, sys

H3_DIR = os.path.expanduser("~/h3.c")
H3_BIN = os.path.join(H3_DIR, "h3")
MODEL = os.path.expanduser("~/models/MiniMax-H3")
LORA_DIR = os.path.expanduser("~/models/h3-loras/pika")
FFMPEG = "/opt/homebrew/bin/ffmpeg"
FFPROBE = "/opt/homebrew/bin/ffprobe"

# 引擎硬限制（h3.c）：帧数只能 5+17k，且视频解码器要求至少一个 22 帧 chunk
FRAME_CHOICES = (22, 39, 56, 73, 90, 107, 124)
MAX_REF_IMAGES, MAX_REF_VIDEOS, MAX_REFS = 9, 3, 12
# 官方 Flex 的 released 时间格（ref2va/manifest.json 里的 sampling.knots）
FLEX_KNOTS = "1000,750,500,250,100,40,0"

# role -> steps -> 权重文件名。LoRA 与步数是配对的，配错不报错、只会静默变差。
# 2026-11-02 之后 8step_hd 那对已删除，6/8 步只剩官方 Flex（见下方 flex6 recipe）。
LORAS = {
    "ref2va": {4: "pika_h3_flex_turbo_4step_ref2va_lite_r32.safetensors",
               6: "pika_h3_flex_ref2va_comfy_bf16.safetensors"},
    "fl2va":  {4: "pika_h3_flex_turbo_4step_fl2va_lite_r32.safetensors",
               6: "pika_h3_flex_fl2va_comfy_bf16.safetensors"},
}

# (路由, 步数) -> 官方 profile。shift 不再由调用方手填。
PROFILES = {
    ("ref2va", 4): dict(shift=12.0, audio_shift=3.0, sampler=None, knots=None),
    ("fl2va",  4): dict(shift=6.0,  audio_shift=3.0, sampler=None, knots=None),
    # Flex 是 post-trained 六步模型，必须在它自己的格子上采样：
    # 通用六步 Euler 同步步数**不等价**（旧建议"不要带 knots"已作废，那是把他们的格
    # 子跑在没人训练过的确定性 Euler 上得出的）。
    ("ref2va", 6): dict(shift=12.0, audio_shift=3.0, sampler="renoise", knots=FLEX_KNOTS),
    ("fl2va",  6): dict(shift=12.0, audio_shift=3.0, sampler="renoise", knots=FLEX_KNOTS),
}

RECIPES = {
    # 官方 profile 档（推荐）：shift 跟着路由走
    "film480":      dict(steps=4, layers=50, int8_row_fc2=False, vae_bf16=True, tok="kv"),
    "film480-flex": dict(steps=6, layers=50, int8_row_fc2=False, vae_bf16=True, tok="kv"),
    # 历史生产档：shift 手填 7、layers 45、int8 FC2 开 —— 两部已交付的片子是这么跑的。
    # 留着只为了复现，新片别用。
    "legacy-shift7": dict(steps=4, layers=45, int8_row_fc2=True, vae_bf16=True,
                          tok="kv", force_shift=7.0, force_audio_shift=3.0),
    # 全保真对照档：F32 VAE、不压 token。只在做 A/B 时用，不是生产路径。
    "film480-reference": dict(steps=4, layers=50, int8_row_fc2=False, vae_bf16=False,
                              tok=None),
    # 刻意做 token 压缩对照时用（全量压缩，比 kv 激进）
    "film480-fulltok": dict(steps=4, layers=50, int8_row_fc2=False, vae_bf16=True,
                            tok="full"),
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
    if steps not in LORAS[role]:
        _fail(f"{role} 没有 {steps} 步权重，可选 {sorted(LORAS[role])}")
    fname = LORAS[role][steps]
    if not os.path.exists(os.path.join(LORA_DIR, fname)):
        _fail(f"权重不在盘上：{fname}（8step_hd 那对已于 2026-11-02 删除）")
    prof = PROFILES.get((role, steps), {})
    shift = r.get("force_shift", prof.get("shift", 12.0))
    audio = r.get("force_audio_shift", prof.get("audio_shift", 3.0))
    return r, fname, shift, audio, prof


def build(prompt, frames, seed, role, out, recipe="film480",
          refs=(), first_frame=None, last_frame=None, frames_dir=None,
          lora_scale=1.0, model=MODEL, width=864, height=480,
          extra=(), audio=None, video_ref=None, shift=None, sampler=None, knots=None):
    """返回 (argv, env)。校验不过直接 SystemExit，不留到引擎里报一样的错。"""
    if frames not in FRAME_CHOICES:
        _fail(f"帧数 {frames} 不合法，只能 {FRAME_CHOICES}（5+17k 且 ≥22）")
    r, fname, r_shift, r_audio, prof = resolve(role, recipe)
    # 调用方可以覆盖，但默认来自 (路由, 步数) 的官方 profile
    use_shift = shift if shift is not None else r_shift
    use_sampler = sampler if sampler is not None else prof.get("sampler")
    use_knots = knots if knots is not None else prof.get("knots")

    # 引擎硬约束：参考与帧锚互斥（full references cannot be combined with frame anchors）
    if refs and (first_frame or last_frame):
        _fail(f"{len(refs)} 张参考图与 --first-frame/--last-frame 互斥；"
              f"要续接就别挂参考图（锚帧本身已带身份与场景）")
    if len(refs) > MAX_REF_IMAGES:
        _fail(f"参考图 {len(refs)} 张 > 上限 {MAX_REF_IMAGES}")

    cmd = [H3_BIN, "-d", model, "-p", prompt,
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
    if r["tok"]:
        cmd += ["--token-reduction"]
    for p in refs:
        cmd += ["--ref-image", p]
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
    cmd += list(extra) + ["-o", out]

    env = dict(os.environ)
    env["PATH"] = "/opt/homebrew/bin:" + env["PATH"]
    env["H3_FFMPEG"], env["H3_FFPROBE"] = FFMPEG, FFPROBE
    if r["tok"] == "kv":
        env["H3_TOKEN_REDUCTION_ATTENTION_ONLY"] = "kv"
    else:
        env.pop("H3_TOKEN_REDUCTION_ATTENTION_ONLY", None)
    if not env.get("H3_ALLOW_INT8_CACHE"):
        env.pop("H3_INT8_CACHE", None)
        env.pop("H3_INT8_CACHE_WRITE", None)
    return cmd, env


def show(cmd, env, out=None):
    """把解析结果打出来 —— 隐形 env 必须显形，否则复现时没人知道跑的是哪档。"""
    toks = env.get("H3_TOKEN_REDUCTION_ATTENTION_ONLY")
    i = cmd.index("-p")
    printable = [c if k != i + 1 else "<prompt>" for k, c in enumerate(cmd)]
    print("  argv: " + " ".join(printable))
    print(f"  env : TOKEN_REDUCTION_ATTENTION_ONLY={toks or '(未设=全量压缩)'}  "
          f"int8缓存={'开' if env.get('H3_INT8_CACHE') else '关'}"
          + (f"  -> {out}" if out else ""))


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
    with open(log, "a") as f:
        return subprocess.run(cmd, cwd=H3_DIR, env=env, stdout=f, stderr=subprocess.STDOUT)


if __name__ == "__main__":
    if "--list" in sys.argv or len(sys.argv) == 1:
        for k, v in RECIPES.items():
            print(f"{k:16} steps={v['steps']} layers={v['layers']} "
                  f"int8={v['int8_row_fc2']} vae_bf16={v['vae_bf16']} tok={v['tok']}"
                  + (f" force_shift={v['force_shift']}" if "force_shift" in v else ""))
        print(f"\n帧数档位: {FRAME_CHOICES}")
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
