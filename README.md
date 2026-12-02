# h3-metal

Native MiniMax-H3 inference for Apple Silicon. The project is being built as a
sequence of working vertical slices: deterministic host/model metadata first,
then portable Metal block parity, prompt encoding, prompt-to-video/audio, and
first/last-frame conditioning and then ordered references.

Prompt-to-video/audio, first/last-frame conditioning, and ordered Ref2VA
image/video/audio references work end to end. The current work is incremental
H3-specific Metal performance and memory optimization on M3 Max and M5 Max.

## Tutorial

### 1. Build and inspect the model

The examples assume that the Hugging Face snapshot is in `./MiniMax-H3` and
that FFmpeg and FFprobe are available on `PATH`.

```sh
make -j8
mkdir -p outputs
./h3 --info -d ./MiniMax-H3
```

`--info` checks the model layout and prints the selected Metal device without
mapping all weights or generating media. Run `./h3 --help` for the complete CLI
reference.

Without `-p`, the same binary starts an Iris-style interactive session:

```sh
./h3 -d ./MiniMax-H3 --width 512 --height 512 --steps 6
```

Type a prompt to generate a numbered video. The session keeps the exact BF16
prompt conditioning, prepared DiT, and video decoder in memory, so repeating a
prompt with another seed avoids loading and encoding them again. Useful commands
are `!status`, `!seed random`, `!seconds 2`, `!show`, `!save output.mp4`, and
`!cache`. Use `!help` for the full, short list.

First/last-frame conditioning is persistent in the session:

```text
h3> !first opening.png
h3> !last ending.png
h3> The camera moves slowly around the subject.
```

Use `!first clear` or `!last clear` to remove an anchor. Generated videos are
written to the session directory printed at startup.

For a general Ref2VA conditioning image, use `!ref-image PATH` instead. Images
are appended in order and exposed to the model as `<Picture 1>`, `<Picture 2>`,
and so on; filenames have no meaning to the model.

```text
h3> !ref-image person.png
h3> Make the person shown in Picture 1 wave to the camera.
```

`!refs` lists the current order, `!ref-remove N` removes one entry, and
`!refs clear` removes them all. Ref2VA references cannot be mixed with
`!first`/`!last` anchors.

### 2. Make a first fast video

Start with the validated balanced preset. It generates 22 frames at 24 fps
(about 0.92 seconds), displays the evolving middle-video frame after every
denoising transition in a supported graphical terminal, and prints phase
timings:

```sh
./h3 --profile \
  -d ./MiniMax-H3 \
  -p "A red fox walks through fresh snow in a pine forest. Medium tracking shot, natural winter light, realistic fur, soft footsteps and wind." \
  --width 512 --height 512 \
  --frames 22 --steps 20 \
  --layers 45 --reuse 2 \
  --show \
  -o outputs/fox-fast.mp4
```

This is deliberately not the most aggressive configuration:

- `--steps 20` performs the default 20 denoising passes.
- `--reuse 2` computes 11 fresh denoiser velocities instead of all 20 and
  extrapolates the skipped transitions.
- `--layers 45` runs 45 of the 50 transformer blocks, reducing both time and
  unified-memory use.
- `--show` is optional. It supports Kitty/Ghostty and
  iTerm2/WezTerm/Konsole graphical protocols. It loads a resident preview VAE,
  displays one representative middle-video frame after every Euler transition,
  and then displays all final frames. Display dimensions default to 2x so the
  image has its intended logical size on macOS Retina screens; use `--zoom 1`
  on a non-HiDPI display. This adds preview decode time and roughly 10 GiB of
  temporary model residency; runs without `--show` are unchanged.
- `--profile` is optional and does not select a different generation path.

The first process invocation also pays model loading and filesystem-cache
costs. Compare performance using repeated runs, and alternate variants when
the machines are warming up because this workload is sensitive to thermal
throttling.

For a very short iteration, request four denoising passes directly:

```sh
./h3 --profile \
  -d ./MiniMax-H3 \
  -p "A red fox walks through fresh snow in a pine forest. Medium tracking shot, natural winter light, realistic fur." \
  --width 512 --height 512 --frames 22 \
  --steps 4 --layers 50 --reuse 1 \
  --show \
  -o outputs/fox-four-step.mp4
```

`--steps N` always means exactly N denoising passes. Four through seven passes
use the same schedule that won the low-budget comparison; increasing from 4
to 7 progressively improves detail and motion. Keep `--reuse 1` at such small
budgets so every requested pass runs the model. `--show` displays one preview
after each pass.

Several tail-heavy schedules were evaluated because most visible cleanup
happens late in a long run. They preserved too few early composition updates
and produced woven texture, weak motion, or clipped colors. The retained mode
uses the released linear base grid with one terminal point. On the 512-square,
22-frame fox test, the selected four-pass result had 0.556 full-video SSIM
against a 29-pass reference; an independent surfer test measured 0.547. The
four-pass denoise took about 3.5 seconds on M5 Max, versus 26.4 seconds for the
reference.

For a low-memory run, add `--ssd-streaming`:

```sh
./h3 --profile \
  -d ./MiniMax-H3 \
  -p "A red fox walks through fresh snow in a pine forest." \
  --width 512 --height 512 --frames 22 --steps 20 \
  --layers 50 --reuse 1 --ssd-streaming \
  -o outputs/fox-ssd.mp4
```

This uses the original BF16 checkpoint without conversion or quantization. It
keeps two DiT blocks in memory and reads the next block from SSD while the GPU
runs the current one. On M5 Max, tracked DiT storage fell from about 36.5 GiB to
2.0 GiB at 512 square and 2.1 GiB at 864x480. A warm 50-block forward measured
1.35 versus 2.49 seconds at 512 square (84% slower), and 2.14 versus 2.68
seconds at 864x480 (26% slower). These are comparisons against the same
full-residency BF16 path, and the results were byte-identical in both checks.

The 2.0--2.1 GiB figure is the DiT's tracked tensor storage, not total system
RAM. Prompt encoding and the two VAEs run in separate phases rather than adding
their full peaks to it; the OS, media buffers, and output resolution still need
headroom. `--show` keeps a preview VAE resident and adds roughly 10 GiB, so omit
it for the lowest-memory run.

SSD streaming is an explicit memory/speed tradeoff and is not the default. It
cannot be combined with `--use-int8-row-fc2`. In an interactive session, use
`!ssd-streaming on`.

### 3. Move toward reference quality

Change one control at a time when evaluating quality. First restore all layers,
then all denoiser evaluations, and finally raise the default 20-pass schedule
to the slower 50-pass reference:

```sh
./h3 --profile \
  -d ./MiniMax-H3 \
  -p "A red fox walks through fresh snow in a pine forest. Medium tracking shot, natural winter light, realistic fur, soft footsteps and wind." \
  --width 512 --height 512 \
  --frames 22 --steps 50 \
  --layers 50 --reuse 1 \
  -o outputs/fox-close.mp4
```

The defaults are `--steps 20 --layers 50 --reuse 1`; keep `--steps 50`
explicit for this close path. It performs 50 complete 50-block denoiser
forwards and is much more expensive than the default, but is the right oracle
when a fast mode changes the subject, anatomy, motion, or composition.
Numerical pixel identity with MLX is not expected because the random-number and
execution engines differ; the depicted content and motion should agree.

### 4. Choose a speed/quality preset

These controls are independent unless noted otherwise:

| Control | Slow reference | Default | Aggressive | Main impact |
|---|---:|---:|---:|---|
| Denoising passes | `--steps 50` | `--steps 20` | `--steps 4..7` | The number always names actual denoising passes. |
| Whole denoiser reuse | `--reuse 1` | `--reuse 2` | `--reuse 3` | At 20 steps: 20, 11, or 8 fresh DiT evaluations. |
| Active DiT blocks | `--layers 50` | `--layers 45` | `--layers 40` | Fewer blocks reduce compute and resident transformer weights. |
| Core residual reuse | `--core-reuse 1` | `--core-reuse 4` | `--core-reuse 6` | Refreshes patch/head work every step but runs the expensive core less often. |
| Token reduction | off | optional | `--token-reduction` | Pairs horizontal video tokens inside middle blocks; faster but may change composition. |
| Internal canvas | output size | `384x384` for 512 square output | `320x320` | Runs DiT/VAE smaller, then upscales with vImage. |

On M5, `--use-int8-row-fc2` uses one activation scale per FC2 row and a single
full-width TensorOps product. It is optional because it is less numerically
conservative than grouped int8. It reduced complete denoiser forwards by about
2.6% in reciprocal tests. The row-scale path uses a 128x256 full-K tile at all
sequence lengths; against the previous 128x128 long-sequence tile, a fixed
1344x768 / 56-frame, 25-layer twelve-run A/B measured 38.349 to 37.970 seconds
(0.99%) with byte-identical output. Set
`H3_DISABLE_INT8_ROW_FC2_N256=1` to restore the narrower tile. Matched four-step
fox and surfer videos kept the same subjects, setting, and motion (full-video
SSIM 0.919 and 0.828). In the interactive session, use `!int8-row-fc2 on`.

`--reuse` and `--core-reuse` are mutually exclusive. Layer thinning can be
combined with either one.

To make the first command faster while keeping its output resolution, add
token reduction:

```sh
./h3 --profile \
  -d ./MiniMax-H3 \
  -p "A surfer riding inside a sharp blue ocean wave, one rider and one white board, realistic spray." \
  --width 512 --height 512 --frames 22 --steps 20 \
  --layers 45 --reuse 2 --token-reduction \
  -o outputs/surfer-fast.mp4
```

At the validated 512 square shape, token reduction cut the `45 layers + reuse
2` denoise profile from 16.69 to 12.60 seconds on the IT M5 Max. Independent
fox and surfer renders stayed coherent, but composition can diverge more from
the close path.

For an aggressive preview, render internally at 320 square and upscale to the
requested 512 square output:

```sh
./h3 --profile \
  -d ./MiniMax-H3 \
  -p "A red fox walking through snow, realistic, tracking shot." \
  --width 512 --height 512 \
  --render-width 320 --render-height 320 \
  --frames 22 --steps 20 --layers 40 --reuse 3 \
  -o outputs/fox-aggressive.mp4
```

This combination produced a clean, recognizable 22-frame fox in validation,
but loses fine detail and can change framing. Do **not** add `--token-reduction`
to both `--layers 40` and `--reuse 3`: that tested combination produced color
ringing, outlines, and ghosted limbs.

As an alternative to whole-velocity reuse, this keeps the timestep-dependent
patch and output heads fresh at every transition:

```sh
./h3 --profile \
  -d ./MiniMax-H3 \
  -p "A surfer riding a blue ocean wave." \
  --width 512 --height 512 --frames 22 --steps 20 \
  --layers 45 --core-reuse 4 \
  -o outputs/surfer-core-reuse.mp4
```

Use `--core-reuse 6` only as an aggressive preview. Values above 6 are not
exposed because validation lost subject fidelity.

### 5. Pick resolution and duration

Width and height must each be multiples of 32, at least 32, and their product
must not exceed `768 * 1344` pixels. Those are mechanical limits, not a promise
that every tiny canvas has good model quality. H3-Base is a 768p model.

| Canvas | Current guidance |
|---|---|
| `512x512` | Safest development size; repeatedly validated with multiple prompts. |
| `768x768` | Validated close-quality square output; substantially more expensive. |
| `1344x768`, `768x1344` | Released 768p-class landscape/portrait limit. |
| `1024x768`, `768x1024` | Valid 4:3 and 3:4 768p-class canvases. |
| `384x384` internal to `512x512` | Validated fast-quality scaling point. |
| `320x320` internal to `512x512` | Validated aggressive scaling point. |
| `256x256` | Native fast-preview canvas with automatic low-resolution RoPE adaptation. |

For a fast native 256-square preview:

```sh
./h3 -d ./MiniMax-H3 \
  -p "A red fox walks through fresh snow in a pine forest." \
  --width 256 --height 256 \
  --frames 22 --steps 20 \
  --layers 50 --reuse 1 \
  -o outputs/fox-256.mp4
```

At 256 square, H3 has only an `8x8` effective spatial-token grid, so it has less
room for fine detail and complex composition. H3 automatically halves spatial
RoPE coordinates at exactly 256 square. This removed repeating lattice
artifacts in long fox renders and stayed coherent on an independent portrait,
without adding tokens or runtime. Use `--use-reference-rope` to restore the
released/MLX coordinates for parity checks. Keep token reduction off at this
size. Native 128 square remains unsupported: its `4x4` token grid did not
recover a recognizable subject even with adjusted RoPE.

`--render-width` and `--render-height` must be set together, must have the same
aspect ratio as the output, and cannot exceed the output dimensions. The model
and VAE use the internal size; terminal frames and the encoded video retain the
requested output size.

H3 emits 24 fps and aligns frame requests upward to `5 + 17*n`:

Use `--seconds N` for a duration-oriented request, or `--frames N` for direct
frame control; the two options are mutually exclusive. Fractional seconds are
accepted. Seconds are converted at 24 fps and then rounded upward to the next
legal H3 temporal shape, so `--seconds 10` produces 243 frames (10.125 seconds).

| Frames | Approximate video duration |
|---:|---:|
| 22 | 0.917 seconds |
| 39 | 1.625 seconds |
| 56 | 2.333 seconds |
| 107 | 4.458 seconds |
| 243 | 10.125 seconds |
| 362 | 15.083 seconds |

Short clips are useful for development. The released workflow is intended for
roughly 4–15 second videos. A request such as `--frames 23` is rounded up to 39
frames rather than producing an arbitrary temporal shape.

### 6. Improve the prompt

A short prompt works, but the released system expects a Context-IR-like
description. State the subject, action, setting, camera, lighting/style, and
desired sound. For example:

```text
Scene: a single red fox in a snow-covered pine forest at dawn.
Action: the fox walks steadily left to right and looks toward the camera once.
Camera: medium-height lateral tracking shot, 50 mm lens, stable framing.
Look: photorealistic fur, cold blue ambient light, warm sunrise rim light.
Audio: soft footsteps in snow, light wind through pine branches, no music.
```

Keep identity and object counts explicit when they matter. `--seed N` controls
the native random stream; the default is 42. Compare options with the same
prompt, seed, resolution, frame count, and step count.

### 7. Preview frames and diagnose performance

- `--show` displays a representative frame after every denoising transition,
  followed by all frames from the completed video. Like Iris, it advertises 2x
  display dimensions by default for Retina terminals; `--zoom N` changes that
  factor without resizing the generated video or the encoded terminal image.
- `--frames-dir DIR` writes final callback frames as PPM files. Intermediate
  `--show` previews are not written there.
- `-o ''` disables MP4 encoding; combine it with `--frames-dir` when FFmpeg is
  unavailable.
- `--profile` reports phase wall time, Metal encoding/wait time, peak live
  tensor storage, cumulative allocation, and dispatch counts.

For example:

```sh
./h3 --profile -d ./MiniMax-H3 -p "A hummingbird hovering over red flowers." \
  --width 512 --height 512 --frames 22 --steps 20 \
  --layers 45 --reuse 2 --frames-dir outputs/hummingbird-frames \
  -o ''
```

### 8. Add image, video, and audio references

First/last-frame anchors select the FL2VA path:

```sh
./h3 -d ./MiniMax-H3 -p "The fox keeps walking through the snow." \
  --width 512 --height 512 --frames 22 --steps 20 \
  --layers 45 --reuse 2 \
  --first-frame fox.png --last-frame fox-later.png \
  -o outputs/fox-anchored.mp4
```

Ordered references select the distinct Ref2VA checkpoint. Use the flag matching
the media semantics:

```sh
# One image reference.
./h3 -d ./MiniMax-H3 -p "Use the animal and setting in the reference." \
  --width 512 --height 512 --frames 22 --steps 20 \
  --ref-image fox.png -o outputs/fox-reference.mp4

# Continue a clip but ignore its soundtrack.
./h3 -d ./MiniMax-H3 -p "Continue the motion in this clip." \
  --width 512 --height 512 --frames 22 --steps 20 \
  --ref-silent-video fox.mp4 -o outputs/fox-video-reference.mp4

# Preserve the clip's embedded audio.
./h3 -d ./MiniMax-H3 -p "Continue this audiovisual scene." \
  --width 512 --height 512 --frames 56 --steps 20 \
  --ref-video fox-with-audio.mp4 -o outputs/fox-video-audio.mp4

# Replace a video's soundtrack explicitly.
./h3 -d ./MiniMax-H3 -p "Continue the scene with the supplied music." \
  --width 512 --height 512 --frames 56 --steps 20 \
  --ref-video-audio silent-fox.mp4 replacement.wav \
  -o outputs/fox-replaced-audio.mp4

# An ordered image plus standalone audio reference.
./h3 -d ./MiniMax-H3 -p "Use the animal and music from the references." \
  --width 512 --height 512 --frames 56 --steps 20 \
  --ref-image fox.png --ref-audio music.wav \
  -o outputs/fox-image-audio.mp4
```

Reference flags may be repeated and their command-line order is preserved.
Standalone audio must accompany an image or video reference. Audio references
must be 2–15 seconds; at most three audio inputs are accepted and their total
decoded duration is capped at 15 seconds.

### 9. Apply a style LoRA

A style LoRA is a safetensors checkpoint with low-rank updates for the
diffusion transformer. The engine merges the updates into the released BF16
DiT weights before the int8 quantization pass, so every generation path
(resident weights, SSD streaming, BF16 fallbacks) uses the adapted model.

```sh
./h3 -d ./MiniMax-H3 -p "A lighthouse in a storm." \
  --lora style/anime-film.safetensors --lora-scale 0.8 \
  --width 512 --height 512 --frames 22 --steps 20 \
  -o outputs/lighthouse-style.mp4
```

`--lora-scale` multiplies the checkpoint alpha and defaults to `1.0`. The
effective strength is `alpha / rank * scale`, where `alpha` comes from the
safetensors metadata (`alpha`, `network_alpha` or `lora_alpha`) and falls back
to the rank when the file carries no metadata. The interactive session offers
the same control with `!lora PATH`, `!lora clear` and `!lora-scale N`; changing
the checkpoint rebuilds the prepared transformer.

Supported adapter names follow the released checkpoint layout:

| Adapter path | Adapted matrix |
| --- | --- |
| `blocks.N.attn.qkv_proj` | fused attention QKV projection |
| `blocks.N.attn.out_proj` | attention output projection |
| `blocks.N.mlp.fc1` | fused MLP gate and up projection |
| `blocks.N.mlp.fc2` | MLP down projection |
| `blocks.N.attn.to_q` / `to_k` / `to_v` | one third of the fused QKV matrix |
| `blocks.N.mlp.gate_proj` / `up_proj` | one half of the fused FC1 matrix |

Common naming conventions are accepted: `lora_A`/`lora_B`, `lora_down`/
`lora_up`, and the `transformer.`, `base_model.model.`, `diffusion_model.` and
`model.` prefixes are stripped. Diffusers names are normalized too:
`transformer_blocks.N.attn.to_out.0` and
`transformer_blocks.N.ff.net.{0.proj,2}` map to H3's `blocks.N.attn` /
`blocks.N.mlp` scopes; the `ff.net.0.proj` B matrix is row-swapped into H3's
`[scale, shift]` fc1 layout. Adapters that do not match the checkpoint
shapes are reported and skipped instead of failing the run.

### 10. Apply a step-acceleration LoRA

Step-acceleration LoRAs (LightX2V, CausVid, Self-Forcing style) are trained
for a small number of denoising steps, so they need the schedule they were
trained with. The engine reads that schedule from the checkpoint metadata and
adopts it automatically:

```sh
./h3 -d ./MiniMax-H3 -p "A lighthouse in a storm." \
  --lora accel/lightx2v-h3.safetensors \
  --width 512 --height 512 --frames 22 -o outputs/lighthouse-fast.mp4
```

The metadata keys `steps` (or `num_steps`, `acceleration_steps`) and `shift`
(or `sigma_shift`, `flow_shift`) carry the recommended values. The engine
prints what it adopted:

```text
h3: LoRA accel/lightx2v-h3.safetensors: 50 adapters, alpha 16, scale 1
h3: LoRA requests 4 denoising steps
h3: LoRA requests a 7 flow shift
```

`--lora-steps N` forces a step count and `--lora-shift S` forces a flow
shift. An explicit `--steps N` keeps the requested step count instead of the
checkpoint recommendation. The interactive session offers the same controls
with `!lora-steps N` and `!lora-shift N`.

**pi-H3 partial support.** Non-DWD pi-H3 2/4-step adapters can be run through
`tools/h3render.py` recipes `pi-2step` / `pi-4step`; they use the pi-Flow knot
grids and merge all 150 DiT LoRA adapters. The remaining 57 full tensors in
those checkpoints (per-block AdaLN, final norm and output heads) are *not*
applied: official pi-H3 uses an 8-dimensional time embedding, while the h3.c
Singularity model uses 2688. Treat these recipes as a fast experimental
schedule + LoRA subset, not a bit-for-bit pi-H3 port. DWD heads are not
implemented.

The merge itself is a single fused Metal pass that adds the low-rank update to
the BF16 weight in place, so it costs one read and one write of the target
matrix. In `--ssd-streaming` mode the merge repeats with every streamed layer
read, which is the price of keeping only two block slots in memory.

### 11. Drive it from a browser

`python3 tools/web/h3_web.py` serves a console on `http://127.0.0.1:8631` that
exposes every option and env knob this README documents. The page itself is the
sibling `tools/web/h3_console.html`, read on every request, so editing the layout
needs no restart. Left side: five categories (常用 / 参考与 LoRA / 提速 / 两趟采样 /
专家，26 个控件与 34 个 `H3_DISABLE_*` 勾选按子组排好) plus a search box that
matches label, flag, env name or hint across all 73 fields - `/` focuses it. The
canvas, frame ladder (`5+17n`), sigma grids and installed LoRAs are one-click
chips, every field shows the exact `--flag` or `H3_ENV` it maps to, and the
deviation chips list what differs from the engine defaults (click one to reset).
`⌘/Ctrl-Enter` starts the job; the right rail keeps the command preview, the
per-phase progress, the output with its md5, the profile lines and the history.

The schedule is validated before the run, not after the weight load: the grid
must be strictly descending, have exactly `steps+1` values, end at 0 unless a
pass-1 dump path is given, stay at 1000 for its first value unless a pass-2 input
latent is given, and `--steps 1` only counts as a refinement pass. A pass-2 input
latent that does not exist yet is refused with a hint to run pass 1 first. The
两趟 tab shows the three-step chain (draft, node lift, tail) and lets the operator
pick a 768p or 960p tail canvas; the lift's `--height`/`--width` are derived from
that choice and a 960p tail adds `--oversize`. Ticking auto-chain submits the
two-step refiner tail when pass 1 finishes; otherwise the console only loads the
parameters and waits. The engine no longer interpolates a mismatched dump.

The form is rendered from the same table the server uses to build argv and env,
so the command line in the preview is the command line that runs - copy it out
and the terminal gets the identical run. Reference media, LoRA and latent paths
are browsable inside the repo, `~/models`, `~/.h3-console`, Desktop, Downloads
and Movies only; nothing reads outside those, and non-`H3_*` env overrides are
rejected. `--port` and `--repo` move the listener, `H3_MODEL_ROOT` and
`H3_CONSOLE_HOME` move the defaults, and `H3_LIFT_SCRIPT` / `H3_LIFT_PYTHON`
point the chained node lift at another install or a python with torch. Terminal-only flags (`--show`, `--zoom`)
are deliberately not exposed. The engine is untouched - it receives the same
flags it already accepts; verified by starting the anchor preset from the page
and clicking 开始生成, which reproduced `2047c792433a29fdc3b424c26e4d53fe` in
74.3 s and printed 与锚点逐位一致 in the result card.

### 12. Optional HQ 4x super resolution (macOS 26+)

`--superres hq4` writes two extra MP4s **after** the main video is finished:
a 4x master and a 2x delivery derivative. It is off by default and does not
change the normal output at all. Both files are built from the in-memory
decoded frames plus the generated audio, so there is no PPM/PNG staging, no
re-decode and no audio remux.

```sh
./h3 -d ./MiniMax-H3 -p "A paper boat on calm water." \
  --width 864 --height 480 --frames 22 --steps 4 \
  --superres hq4 -o outputs/clip.mp4
# writes outputs/clip.mp4, outputs/clip_hq4x.mp4 (3456x1920, CRF 10 master)
# and outputs/clip_hq2x.mp4 (1728x960, CRF 18 delivery)
```

`--superres-output PATH` overrides the derived `<stem>_hq4x.mp4` master name;
`--superres-final PATH` overrides the `<stem>_hq2x.mp4` derivative.

The delivery pipeline is **lossless float -> CRF 10 master -> lanczos down 2x
-> CRF 18 final**. The master keeps the generated high frequencies; the
downscale averages the finest ones out before the delivery quantizer sees
them, so the 2x file keeps most of the perceived sharpness at a fraction of
the master's size. Derive once, at the end: never re-encode an already-CRF-18
file, and never downscale after a lossy 18 pass if a cleaner source exists.

`--superres-crf N` sets the H.264 CRF for **only** the 4x master (default 10;
the main output and the CRF 18 derivative are unchanged). This matters more
than it looks: HQ 4x generates fine high-frequency detail and a delivery CRF
quantizes most of it away. Measured on one 864x480 -> 3456x1920 frame,
relative to the lossless 4x frame: CRF 18 keeps ~39% of the edge sharpness,
CRF 12 ~73%, CRF 10 ~92%, at roughly 1x / 4x / 6.6x file size. Re-verified
from the same lossless frame (`outputs/vtsr/e2e/hq_lossless.ppm`, sharpness =
normalized Laplacian variance): 38.7% / 72.4% / 91.5%, and at CRF 18 yuv444p
measures the same as yuv420p (38.5%) — the loss there is CRF quantization,
not chroma subsampling. Downscaling first changes the picture: lossless ->
down 2x -> CRF 18 keeps ~85% at 2x resolution, and routing through the CRF 10
master first costs nothing measurable (same-source e2e: 86.2% via the master
vs 85.5% direct, within metric noise). On that run the 4x CRF 10 master was
13.2 MB and the 2x CRF 18 delivery file 0.62 MB — 21x smaller — with the
audio copied, not re-encoded.

`--superres-pix-fmt FMT` selects the 4x file's pixel format: `yuv420p`
(default), `yuv444p`, or `yuv444p10le`. The whole super-resolved chain is
float: the VAE decode feeds the scaler as f32 (no RGB24 quantization before
it, which the scaler would amplify as banding), and the scaler's RGBA16F
output streams to ffmpeg as `gbrpf32le` (no RGB24 rounding after it). The
10-bit 4:4:4 route keeps the sub-8-bit gradients and full chroma resolution
that the 8-bit 4:2:0 default discards; a float ramp through it holds 876 luma
levels at CRF 0 versus 220 for yuv420p. **x264's CRF scale is bit-depth
dependent**: at 10-bit, CRF 10 keeps only ~65% sharpness while CRF 4 keeps
~100% (the quantizer offset is about 6), so pair `yuv444p10le` with
`--superres-crf 4`..`6`, not 10-12. The 10-bit file is a delivery master —
many players only handle 8-bit 4:2:0 H.264.

```sh
./h3 ... --superres hq4 --superres-pix-fmt yuv444p10le --superres-crf 4 \
  -o outputs/clip.mp4   # clip_hq4x.mp4 is a 10-bit 4:4:4 master
```

- Backed by Apple `VTFrameProcessor` / `VTSuperResolutionScalerConfiguration`,
  weak-linked so the binary still launches on older macOS. On an unsupported
  system, or before the on-device ML model has been downloaded, `--superres hq4`
  fails a preflight **before** generation starts instead of wasting a render.
- `inputType=image` (single frame, no temporal references) is deliberate and
  remains the default. H3 VAE frames carry no sub-pixel jitter, depth or
  ground-truth motion, so the video backend can reproject unrelated history.
  `H3_SUPERRES_HQ4_VIDEO=1` is an experimental opt-in to the Video backend with
  one previous source/output pair and Sequential submission. A same-source
  56-frame 896x512 A/B did not improve temporal stability: luma MAD fell 4.2%,
  but high-frequency temporal MAD rose 4.1% overall and 13.6% on static wood;
  it also softened face/fur, darkened mean luma by 7.1%, and cost 28.6% more
  time. Keep it off for H3 output.
- The HQ image input must be at most 1920 on each side; the video input is at
  most 1920x1080. The cap applies to the input, not the 4x output. Output is
  always exactly 4x with no cover/fit resampling - use an external scaler when
  the delivery size differs.
- The `h3_superres_hq4_rgb24` API stays bit-identical to the standalone
  `outputs/vtsr/vtsr.m --mode hq --type image` tool (it is a thin u8 wrapper
  over the float core; verified 0 differing bytes on a same-source frame).
  The engine itself feeds the float API. Same-source A/B on the VAE's f32
  output: 16.5% of the 4x pixels differ from the u8-quantized route (max
  12/255, PSNR 54.7 dB between routes) while edge sharpness is unchanged
  (ratio 1.0004) — the float feed preserves sub-8-bit gradients the scaler
  would otherwise amplify as banding, it does not add sharpness. Roughly
  0.15-0.33 s/frame at 864x480 on this machine, plus the extra H.264 encode.

### 13. Generate a still image

`--still` writes one PNG instead of a video and defaults to 22 frames at
1024x1024. The engine still runs the smallest trained decoder chunk (22
frames, 7 latent time tokens) because the video VAE needs it, keeps the
sharpest frame, and discards the rest; audio decoding and MP4 encoding are
skipped entirely.

```sh
./h3 -d ./MiniMax-H3 -p "A red fox sits in fresh snow at dawn." \
  --still --steps 6 -o outputs/fox.png
```

Frame selection is reference-free: Laplacian variance (fine detail) weighted
by a contrast term and an exposure guard. The chosen frame and its score are
reported, so a surprising pick is visible rather than silent:

```text
h3: wrote still outputs/fox.png (frame 7 of 22, sharpness 1843.2, contrast 52.4, luma 131.0)
```

The 22 decoded frames stay in memory: nothing but the selected PNG is written.
`--frames-dir` is ignored under `--still` so no PPM intermediates are left
behind (the `~/.cache/h3` entry is the reusable int8/conditioning cache, not a
per-run artifact).

`--still` raises the canvas ceiling to four times the released 768p budget
(4,128,768 pixels), which covers 1080p and 2K without `--oversize`:

```sh
./h3 -d ./MiniMax-H3 -p "..." --still \
  --width 2048 --height 1152 --steps 6 -o outputs/fox-2k.png
```

`--still --frames 1` selects image mode instead: the DiT runs one video latent
token and one dummy audio token for the joint layout, and the non-resident
chunked VAE decodes that token with frozen padding. At 1024x1024 with flex LoRA
at six steps, denoise falls from 132.9 s to 8.8 s and the whole run from 224.1 s
to 59.9 s (another sample of the same recipe took 89.2 s right after a 22-frame
run had heated the GPU). Decoding is bit-identical to a full 7-token chunk whose
tokens repeat the single frame (frame 0 MAD 0), so image mode adds no special
VAE path. Sharpness is latent-driven: dense textures such as fur decode sharper
than a 22-frame still (fox prompt: Laplacian variance 523 versus 21) while
portraits stay natural. The single-token noise layout differs from the 7-token
chunk, so the same seed composes a different image. Image mode rejects draft
steps but accepts image references; reference video and audio require the video
path. Without `--still`, a request below 22 frames still runs the 22-frame chunk
and produces that short video. `--still` is mutually exclusive with `--seconds`
and `--superres hq4`.

Production recipes at 1024x1024, seed 101:

```sh
# text-to-image, no LoRA
./h3 -d ./MiniMax-H3 -p "..." --still --frames 1 --steps 12 --shift 12 \
  --sampler ab2 -o out.png

# text-to-image with finer hair and fur detail
./h3 -d ./MiniMax-H3 -p "..." --still --frames 1 --steps 6 --shift 12 \
  --sampler renoise --knots 1000,750,500,250,100,40,0 \
  --lora pika_h3_flex_fl2va_comfy_bf16.safetensors -o out.png

# reference image: Ref2VA checkpoint, so pair it with the ref2va LoRA
./h3 -d ./MiniMax-H3 -p "the man in the reference image, sitting, blue jacket" \
  --still --frames 1 --steps 6 --shift 12 --sampler renoise \
  --knots 1000,750,500,250,100,40,0 --ref-image man.png \
  --lora pika_h3_flex_ref2va_comfy_bf16.safetensors -o out.png
```

Image references keep the subject's identity at a stylistic level, not a
pixel-identical face: pose, camera angle, clothing colour, and scene follow the
prompt, while the reference also transfers its texture and sharpness. Reference
video and audio are rejected in image mode.

Stills also accept the ordered Ref2VA references on the 22-frame path: repeat
`--ref-image` and the prompt addresses them as `<Picture 1>`, `<Picture 2>`,
and so on.

```sh
./h3 -d ./MiniMax-H3 -p "Picture 1 is the subject, Picture 2 is the setting." \
  --still --width 1024 --height 1024 \
  --ref-image subject.png --ref-image setting.png -o outputs/multi.png
```

### Reference strength (`--ref-strength`)

`--ref-strength N` controls how strongly the ordered Ref2VA references steer
the result, in `[0, 2]` (default `1.0`). It scales the reference tokens' value
rows inside every DiT self-attention block — the same mechanism as ComfyUI's
`reference_strength` in Wan Animate (`v[:, :hw] *= reference_strength`) — so it
changes how much the references contribute without touching their attention
weights or the target streams. It applies to `--ref-image`, `--ref-video`,
`--ref-silent-video`, `--ref-video-audio` and `--ref-audio`; first/last-frame
keyframes are not affected.

- `1.0` (default) is the exact reference path — byte-for-byte unchanged.
- `0` ignores the references' appearance (identity/colour/texture stop
  following), useful for finding the prompt-only baseline without removing the
  reference tokens from the layout.
- `2` doubles their contribution; values above ~1.5 tend to overfit the
  reference pose/texture.

```sh
./h3 -d ./MiniMax-H3 -p "the man from the reference, walking, dusk" \
  --ref-image man.png --ref-strength 0.6 -o out.png
```

The value is also settable in the interactive shell with `!ref-strength N`
(`!ref-strength` shows the current value) and in the web console under
"参考强度 Ref2VA". The resident server accepts `"ref-strength": N` in the
generate request.

### Condition determinism (`--cond-aug`)

`--cond-aug N` sets how deterministic the visual keyframe/Ref2VA conditions
are, in `[0, 1]` (default `0.999`). It is the same mechanism as ComfyUI's
`visual_cond_noise_aug`: each condition latent is mixed with seeded Gaussian
noise as `aug*latent + (1-aug)*noise` (the RNG restarts from `--seed` for each
condition), and the condition tokens' timestep is pinned at `aug`. This is a
different axis from `--ref-strength`: that one scales the reference tokens'
attention value; this one changes how clean the conditioning signal itself is.

- `0.999` (default) mixes 0.1% noise — byte-identical to the historic h3.c
  behaviour and ComfyUI's default.
- `1.0` makes the conditions fully exact (no injected noise).
- Lower values (`0.7`, `0.5`, …) make the conditioning progressively less
  deterministic; the references still enter the layout but carry a noisier
  signal, which reduces how tightly identity/appearance is reproduced.

The value is settable with `!cond-aug N` in the interactive shell, under
"条件确定性" in the web console, and as `"cond-aug": N` in resident-server
requests. `--ref-strength` and `--cond-aug` compose independently.

## Tests and runtime requirements

```sh
make test
make parity
```

`make test` runs the deterministic host suite and, when the ignored MLX fixture
is installed under `misc/fixtures/`, compiles the Metal source at runtime and
checks a complete toy H3 block against named MLX outputs. Runtime compilation is
intentional: it follows Iris and does not require Xcode's optional offline Metal
toolchain. The test covers both an F32 diagnosis path and the production BF16
storage path; wide BF16 matrix products and SDPA use cached MPSGraph graphs, with
direct Metal correctness fallbacks. `make parity` runs only those Metal/MLX
checks.

FFmpeg and FFprobe must be available on `PATH` for media inputs and MP4 output
(`H3_FFMPEG` and `H3_FFPROBE` may select explicit executables). Generated RGB24 and
32 kHz stereo F32 PCM are fed through concurrent pipes; no intermediate
uncompressed media file is created.

## Implementation and performance notes

The remainder documents the implementation behind the tutorial presets and the
environment variables retained for exact A/B diagnosis.

### Sampler and DiT controls

The default sampler uses the released shifted video/audio schedule. `--steps`
always names the number of denoising passes, with terminal zero added after the
last pass. Whole-denoiser reuse evaluates the first and last pass plus every
requested interval, then extrapolates skipped video and audio velocities on
their independent schedules. With very small step counts, keep `--reuse 1`.

For the low-budget path, the released linear base grid won against
actual-video-sigma linear spacing,
quadratic and cubic warps, exact 30-point tail subsets, mild power warps,
zero-order held full-grid velocities, linear velocity extrapolation, and RES.
The more tail-heavy candidates often sharpened the subject but damaged motion
or left a repetitive woven background; sparse RES and long extrapolation
intervals failed much more visibly.

Layer thinning ranks the checkpoint's actual AdaLN gates while protecting
structurally important first and final blocks. Unused weights and schedule
tensors are not retained, so `--layers 45` and `--layers 40` reduce both
transformer time and unified-memory use. Core reuse holds the previous full
transformer residual while refreshing the patch projection and timestep-aware
head; it remains mutually exclusive with whole-velocity reuse.

### Exact DiT fusions

Every active DiT block fuses its attention residual gate with the following MLP
AdaLN. The rounded BF16 residual is still written exactly, but the same row is
kept in threadgroup memory for normalization, eliminating one dispatch and one
global reread. Away from token-reduction boundaries, the MLP residual gate also
produces the next block's attention AdaLN and carries that normalized state
across the loop. `H3_DISABLE_FUSED_GATE_ADALN=1` and
`H3_DISABLE_FUSED_CROSS_BLOCK_ADALN=1` restore the two-kernel oracles.
The final audio/video AdaLN kernels bind directly to offsets in the residual
stream, avoiding two slice blits and 18.8 MiB of scratch at 512x512 (29.4 MiB
at the 864-class benchmark shape).
`H3_DISABLE_FUSED_FINAL_SLICE=1` restores the copy-plus-AdaLN oracle at load.
The BF16 final heads then apply AdaLN while loading their 16x16 projection
tiles, preserving the standalone rounding and accumulation order while
removing another equally sized normalized activation. The two optimizations
together save 37.5/58.9 MiB. `H3_DISABLE_FUSED_FINAL_HEAD=1` restores the
offset-AdaLN-plus-linear oracle at load.

### Token-reduction internals

`--token-reduction` is an independent aggressive DiT mode. After block 3 it
pairs adjacent horizontal target-video tokens while leaving text, audio,
conditions, and reference tokens exact. The complete full-resolution state is
kept as a bypass. During the first ten noisy evaluations it restores before
block 40; subsequent detail-forming evaluations restore before block 30. Each
token returns as its original value plus the update learned by its pair, so
within-pair detail is not discarded.
The pooling kernel writes only true-pair baselines into a dense tail of the
already allocated attention scratch buffer; odd-width singleton tokens need no
baseline. The full bypass uses the oversized QKV tail when it fits, with a
guarded dedicated fallback only for reference-heavy layouts. Common text-only
canvases therefore add no activation arena at any token-grid width. Pooling
also snapshots both source tokens while their BF16 values are already in
registers, avoiding a separate full-hidden blit and redundant source read. The
same entry kernel keeps each pooled row in threadgroup memory and emits the
first reduced block's attention AdaLN, eliminating another global residual read.
At the restore boundary, the first full-resolution attention AdaLN is fused
into expansion: a 10.5 KiB threadgroup row avoids a global residual reread while
still writing the exact bypass needed by the following residual branch.
On a thermal-balanced 512x512x22, 19-forward IT M5 Max A/B this reduced denoise
time from 39.13 to 28.06 seconds (28.3%). Final video/audio latent relative L2
was 5.56%/15.14%. First/middle/last fox frames retained one clean muzzle,
coherent legs, and sharp fur; an independent surfer remained consistent with
one rider and board through the wave spray. It changes composition and is
therefore opt-in rather than the close-reference default.
`H3_TOKEN_REDUCTION_GROUP=N` generalizes the fixed 2:1 horizontal merge to N
adjacent target tokens (2..64, default 2). `N=2` keeps the original pair kernels
byte-for-byte; `N>2` routes through the generalized group kernels with an
explicit per-row source table and averages N source rows. `H3_TOKEN_REDUCTION_MAP=<path>`
replaces the spatial pairing with an explicit content-derived partition over the
video rows (see `outputs/tr_group_ab/make_map.py` for a cosine-similarity/ToMe
generator). The map format is prompt-independent: `<4I>` magic `0x48334752`,
group, video_rows, reduced_video_rows, then one u32 group id per video row.
Group kernels use the same full-resolution bypass/delta restore, so any group
size remains a lossy-but-structured approximation rather than a hard crop.

`H3_TOKEN_REDUCTION_BLOCKS` can override the later `4:30` interval;
`H3_TOKEN_REDUCTION_EARLY=STEPS:END` overrides the early schedule and `0`
disables it. `H3_TOKEN_REDUCTION_STEPS=BEGIN:END` restricts the reduction to the
denoiser-step window `[BEGIN, END)` (default covers every step, so it is
bit-identical when unset); it narrows the reduction to a chosen subset of steps
within a token-reduction run, e.g. only the tail steps `2:4`.
`H3_DISABLE_TOKEN_REDUCTION=1` provides an in-context exact oracle.

**Token reduction and Sol-Attn can be enabled together.** Passing both
`--token-reduction` and `--attention sol` is accepted. They never stack on the
same rows: while the merged grid is active in `[BEGIN, END)`, Sol-Attn is
suspended and attention stays dense on the merged tokens; before/after that
window the full grid is restored and Sol-Attn routes normally. This avoids the
old composition error (0.73–0.78 SSIM vs dense when both routed the same rows).
Use `H3_SPARSE_DIAG=1` to confirm which steps actually routed, and
`H3_SPARSE_START` / `H3_SPARSE_MIN_TOKENS` to control where sparse begins.
`H3_DISABLE_FUSED_TOKEN_POOL_ADALN=1` and
`H3_DISABLE_FUSED_TOKEN_ADALN=1` independently restore the two-kernel entry and
exit boundaries for diagnosis.

`H3_TOKEN_REDUCTION_ATTENTION_ONLY=1` replaces the pooled stack with
attention-only merging. The residual stream, attention residual gate, and MLP
stay on the full token grid; each reduced block pools the current residual,
applies attention AdaLN to the pooled row, runs QKV/SDPA/out-projection on the
paired grid, broadcasts that branch to every full-resolution child, and then
gates the full residual and runs the MLP on full tokens. The branch broadcast
uses a dedicated `h3_token_gather_bf16` kernel over the existing parent map, so
text, audio, condition, and reference rows remain exact. Because the full
stream is live, the pool runs at the start of every reduced block and no
full-grid AdaLN may be fused across a reduced-block boundary.
On 864x480x56 turbo8 8@7 the 4:30 stack cut denoise from 204.8 to 133.5 s with
SSIM 0.689 and PSNR 17.78 dB against the untouched run; full token reduction on
the same schedule reached 107.5 s at 0.671 / 16.69 dB. The full-token MLP keeps
noticeably more fur detail, at a smaller speedup. At 12@16 the same stack took
190.4 s against 233.2 s base and 166.7 s for full reduction (SSIM 0.714 versus
0.754), but every `--shift 16` configuration tested is run-to-run
nondeterministic: identical runs land on one of two outputs that differ by
0.75-0.85 SSIM, so those two numbers are single draws. The `--shift 7` 8-step
turbo recipe is bit-identical across repeated runs and carries every other
number in this section. It adds one full-width residual snapshot and one branch
buffer (2 x `sequence * HIDDEN` BF16) and forces the snapshot out of the QKV
tail.

`H3_TOKEN_REDUCTION_ATTENTION_ONLY=kv` is the narrower variant: QKV, the
attention residual, output projection, and the MLP all stay full-resolution and
only the SDPA key/value set is pooled right after RoPE. Queries keep their own
rows, so no branch broadcast is needed; `h3_token_pool_avg_bf16` averages the
paired rows in the projection's layout (head-major or row-major) and
`h3_gpu_sdpa_bf16_split` runs MPSGraph SDPA with unequal query/key lengths.
On 864x480x56 turbo8 8@7 this cut denoise from 204.8 to 161.6 s; on 1280x704x56
it took 486.5 s against 610.0 s untouched and 433.1 s for the broadcast variant,
with SSIM 0.680 versus 0.653. High-frequency energy stays at 0.9-1.1x the
untouched render for both attention-only modes but falls to ~0.7x under full
token reduction, confirming that the full-token MLP is what preserves detail.
Relative SSIM flips between canvases because 8-step trajectories drift; neither
attention-only mode is an exact win.
Token reduction composes cleanly with the validated `--layers 45 --reuse 2`
settings: on the same 512 benchmark it reduced that profile from 16.69 to
12.60 seconds (24.5% marginal), and independent fox and surfer renders stayed
coherent. Do not combine it with both `--layers 40` and `--reuse 3`; that
6.47-second experiment produced chromatic ringing and ghosted limbs despite
acceptable latent norms.

### Internal canvas and video VAE

`--render-width` and `--render-height` run the model and VAE on a lower
same-aspect internal canvas, then high-quality vImage-scale RGB frames to the
requested output size before callbacks, terminal display, and encoding. This is an
explicit quality/speed tradeoff: a measured 384-to-512 prompt render reduced
M5 DiT time by 33% and video-VAE time by 18% while retaining a clean,
recognizable photorealistic result. Both values must be multiples of 32; the
exact output canvas remains the default.
For square 512 output, 384 is the fast-quality point and 320 is the validated
aggressive point. The latter produced a coherent walking fox and repeated at
8.02 seconds of DiT versus about 15.82 seconds natively. Native 256 uses the
same-cost spatial-RoPE adaptation described above; it remains a fast composition
preview rather than a substitute for a 512- or 768-class final render.
The video VAE automatically chooses a 256-320 pixel spatial tile from the
requested canvas geometry, minimizing repeated overlap work while keeping peak
storage bounded. That choice is a cost heuristic, not the model's own spec: the
released `video_vae/config.json` declares `vae_tile_size = 256` (with
`vae_tile_overlap_min = 64`), and it matters because the decoder's RoPE
normalizes coordinates over the **tile** extent, so every tile is decoded as if
it were the whole picture and a tile that is not the declared one changes the
positional frequency of every cell.

Measured on a real 1344x768 latent, decoding the same bytes with different tile
plans (raw f32 output, no encoder in the loop), difference against the declared
256 as a share of signal: **320 = 4.2%, 512 = 13.2%, a single 1536 tile =
21.6%** - and a per-cell mesh grows visibly in exactly that order, with colour
fringing at 1x1. The cost also runs the wrong way for "bigger is better" at this
canvas: 73 s (5x3), 113 s (3x2), 131 s (1x1), peak 4.87 / 5.43 / 7.80 GiB. The
earlier 512-pixel-tile speed win was measured at 512x512x22 in F32, where a
single tile does fit the frame; it does not generalize.

The artifact is best seen **in motion**, not in a still: the frame-to-frame
standard deviation of the high-pass map, measured inside each plan's own blend
bands, is **+1.13 sigma** in the y bands at the default 320 plan - the bands
flicker far more than the rest of the frame, which is what reads as a grid that
stays put while content moves through it. With the declared tile size it drops
to **+0.15 sigma**, a 7.8x reduction, for no end-to-end cost (two identical
768p/56f two-step tails: 298 s versus 299 s).

`H3_VAE_SPEC_TILING=0` restores the old cost planner. The planner is now the
fallback, used only when a checkpoint's config declares no usable
`vae_tile_size` (in which case the run says so on stderr). Making the declared
geometry the default changes the decoded pixels - about 9% of signal on the
768p tail measured above - and it is the reason the video encoder and decoder
finally agree, since the encoder already tiled at 256 unconditionally.
`H3_VAE_TILE_PIXELS` still overrides everything (accepted up to 4096, rejected
out loud beyond that) for diagnosis. A frame-normalized RoPE with per-tile
offsets was tried first and **rejected by measurement**: it moved the 320 plan
17.3% *away* from the declared reference and produced a visible grid where the
crop had been smooth, so tile-local normalization is the trained convention and
the tile size is the knob.

Regression anchor for this change (exact command, because a fingerprint without
its command line is worthless):

```sh
./h3 -d ./MiniMax-H3 \
  -p "A red fox walks through fresh snow in a pine forest. Medium tracking shot, natural winter light, realistic fur, soft footsteps and wind." \
  --width 512 --height 512 --frames 22 --steps 4 --seed 42
```

which yields `2047c792433a29fdc3b424c26e4d53fe` with the declared tiling and
`663184144589f65c882806f5db2420ad` with `H3_VAE_SPEC_TILING=0` (87 s versus
70 s).

The time axis of the same RoPE normalizes over the 7-latent-frame decode window,
which looks like the temporal twin of that spatial bug and is not. A test that
switched the denominator to the 17-frame clip length (5 latent frames) on two
otherwise identical 124-frame renders - conditioning pinned, same seed, same
sampling, joins at frames 17/34/51/68/85/102 - made the joins *worse*: the
join-to-interior per-frame high-pass ratio went from **1.06 to 2.33** and the
period-17 component of the per-frame high-pass energy from **1.5x to 52.2x** the
in-band median, at the same mean texture level (56.2 vs 56.0). The window
normalization is therefore correct as implemented, and `vae_clip_length = 17`
describes the output stride - which the engine already matches - not the
normalization extent. That also closes the temporal-halo question: the
2-latent-frame halo is the declared structure, so the 17.9% redundant frames at
56 and 26.7% at 243 are not recoverable without deviating from the reference
geometry.
The resident decoder runs in BF16 by default. It stores
its weights and activations as BF16 and runs the whole block stack (RMSNorm,
QKV, QK-norm/RoPE, attention, MLP, residuals) in BF16, casting only the final
patches back to F32. Against an F32 reference the decoded frames measure
44.2-44.9 dB PSNR (worst single frame 43.6 dB, abs-max 0.057 on 0-1 pixels) at
256, 512 and 1280x704; resident Metal storage drops from 9.45 to 4.75 GiB and
one-chunk decode wall time drops 2.6x at 256, 3.4x at 512 and 3.9x at
1280x704. BF16 mode reads the F32 checkpoint payload and converts on the host
before uploading, so the weights never exist in F32 on the GPU and the load
does not pay one cast round-trip per tensor.
Pass `--vae-f32` (equivalent to `H3_VAE_COMPUTE_MODE=f32`) to restore the F32
reference path, which is bit-identical to earlier releases; the mode is fixed
for the life of the process, so it cannot be toggled
from the interactive `!` commands after the video decoder exists.

`H3_VAE_TENSOR_MLP=1` enables an opt-in M5 TensorOps VAE path: FC1 bias and
SwiGLU are fused without materializing the 16,384-wide FC1 tensor, and the
attention-output/FC2 projections fuse their bias and scaled-residual epilogue.
Morton4 tile scheduling with 64x128 TensorOps tiles is used for both fused
kernels. On the 1344x768 / 56-frame resident decoder this reduced wall time from
71-77 s to about 62 s on both the base and Singularity checkpoints. The path is
not bit-identical: a small-canvas
raw-RGB A/B measured 45.23 dB (abs-max 0.0316 on 0-1 pixels), and the base 512x512
end-to-end anchor measured 57.41 dB / MAD 0.117 with an identical DiT latent.
`H3_DISABLE_VAE_MORTON4=1` restores grid-order dispatch for diagnosis.
`H3_VAE_OP_PROFILE=1` reports per-operator host encode time;
`H3_VAE_OP_GPU_PROFILE=1` additionally submits after each operator and reports
isolated wait time (diagnostic only).

### Weight residency and streamed prompt encoding

On M5-class GPUs, persistent transformer weights are mapped directly from their
safetensor shards instead of copied into anonymous shared buffers. This keeps
the 37 GiB model file-backed/reclaimable and slightly improves total transformer
time; M3 uses the faster copied-buffer path. `H3_ZERO_COPY_WEIGHTS=0` disables
the M5 selection for diagnostics.
The streamed Qwen text encoder preallocates a small ring of future layer
buffers and fills them on eight I/O workers while Metal executes the current
layer. The default ring depth is two layers on M3/older hardware and three on
M5, where the target machine has 128 GiB. `H3_QWEN_PREFETCH=0` restores the
single-layer synchronous reference path; values 1-8 select the worker count,
and `H3_QWEN_PREFETCH_DEPTH=1` through `6` overrides the ring depth.

`--ssd-streaming` is a separate, more aggressive residency mode for the DiT.
Only its small per-block normalization weights remain resident. Two complete
BF16 matrix slots alternate while a background reader fills the next slot in
checkpoint-offset order; the current Metal command buffer runs concurrently.
Darwin uncached reads avoid retaining a second copy in the filesystem cache.
The first active block is prefetched again during the final block, so a cached
interactive DiT is ready for its next denoiser evaluation. Measurements reached
about 13--14.6 GiB/s from the internal SSD. `H3_PROFILE=1` reports total bytes,
read throughput, and the part of the read wait that was not hidden by GPU work.

A style LoRA is merged into the same weights, so the merge follows the
residency mode. Resident blocks are merged right after they are read from the
checkpoint and before the int8 quantization pass. Streamed blocks are merged
into their slot as soon as the background reader finishes, inside the command
buffer that runs the next block. The merge evaluates the low-rank update with
a tiled 16x16 product in F32 and rounds the result back to BF16 in the same
pass, so it reads and writes the target matrix exactly once and needs no
large temporary buffers.

### Pruned AdaLN curves and Open-H3 Sharp branches

The engine accepts the pruned MiniMax-H3 AdaLN layout used by Open-H3
Regenerate-2K. A curve model supplies `adaln_t_table` plus the narrow
`adaln_proj.linear` weights; the main `-d` checkpoint still supplies the DiT
core, text refiner, norms and output heads. The table is F32 `[rows, 8]` (the
released Ref2VA file uses 1025 rows), and timesteps are clamped to `[0, 1]` and
linearly interpolated in F32 before the per-block projections. AdaLN weights
and biases may be F32, BF16 or F16.

Use `--adaln-curve-model PATH` for the pruned safetensors file. Open-H3's Sharp
branches are AdaLN-only `curve_A`/`curve_B` adapters and load separately from the
main LoRA:

```sh
./h3 -d MODEL_DIR \
  --adaln-curve-model minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --lora open_h3_regenerate_2k_lora.safetensors \
  --adaln-lora sharp_curve_branches.safetensors \
  --adaln-lora-scale 1.0 --steps 2 --audio-frozen --init-latent draft.bin
```

The two LoRAs have independent strengths. AdaLN tables are materialized once
per sigma grid and cached as usual; the cache key includes the curve-model
identity and any AdaLN-bearing LoRA, so a full-model AdaLN cache cannot be
reused for a different curve branch.

### Derived-state cache (opt-in)

`H3_INT8_CACHE=<dir>` persists two derived products of the checkpoint so later
loads skip the work that produced them. Both are written from the exact tensors
the kernels consume, so a hit cannot change a frame.

- `<dir>/<hash>/adaln.bin` holds the materialized AdaLN modulation tables for
  one sigma grid: 50 block tables plus the final table, `time_rows × 96,768`
  BF16 each (65 MB at 4 steps, 215 MB at 20). It removes the ~24 GiB AdaLN
  read and the 50 projections per load. The key covers the step count, both
  flow shifts, the conditioning flags, and the row count.
- `<dir>/<hash>/block-NN.bin` holds each block's post-LoRA int8
  qkv/out/fc1/fc2 matrices and their per-row scales (385 MB per block, 18 GiB
  for all 50). It removes the BF16 reads and the quantization pass. The key
  covers the LoRA file identity and scale; the cache is skipped under
  `--ssd-streaming` and under any `H3_INT8_KEEP_BF16_*` flag.

The hash covers every shard's path, size, and mtime, so a replaced checkpoint
misses. `INT8_CACHE_VERSION` in `h3_dit.c` must be bumped when the quantizer or
the row-scale layout changes; a mismatch is rejected and recomputed rather than
trusted. Enabling the directory only *reads*: a run never writes unless you also
set `H3_INT8_CACHE_WRITE=1`, because one populated variant costs about 18 GiB. On an M5 Pro at
512x512, 22 frames, 4 steps: DiT load 36.6 s without the cache, 24.9 s with the
AdaLN tables, 8.4 s with both; the whole DiT phase drops from 64.4 s to 29.1 s
with byte-identical frames. The first run pays the 18 GiB write, and the cache
directory wants roughly 19 GiB of free space.

The conditioning cache is **always on**: every run reads it and every run fills
it, because skipping encoders never changes a byte of what the DiT consumes.
`H3_COND_CACHE=<dir>` only redirects the root; without it entries live under
`$XDG_CACHE_HOME/h3/h3-cond-v2/` or `~/.cache/h3/h3-cond-v2/`. The store is
capped at 20 entries and each write evicts the least recently written ones, so
an always-on cache cannot grow without bound - the eviction count is printed
with the write line. Entries are small (about 11 MB of embedding plus a few MB
of rows).

What it persists is the Qwen text embedding, the reference-image condition rows
from the video VAE encoder, the DiT modality tags and the reference layout, so a
later run with the same inputs skips the encoders entirely. A hit measured 114 s
to 77 s at 864x480 and 22 frames, which is the ~74 s of text, vision and
reference encoding a 1344x768 run pays.

The key covers the prompt, the reference files, `--frames`,
`--reference-image-size` and - in place of the render canvas - **the media
canvas each reference actually gets resampled to**, but **not** the seed. Size
therefore drops out of the hit condition exactly when it is irrelevant and
stays in when it is not: `h3_reference_image_canvas` clamps a reference's scale
to 1.0 whenever the source is smaller than the target area, so the same 640x640
refs at 864x480 and 1344x768 resolve to the same media canvas and one entry
serves both - which is the two-pass tail carrying pass 1's conditioning,
measured 310 s against 342 s for recomputing it, with the same detail and 0.99
composition correlation. With 1024x1024 refs the scale is below 1.0 at 864x480
and the conditioning genuinely differs, so an unpaired run misses and rebuilds
it rather than silently packing a larger conditioning into a smaller canvas - a
two-pass pair overrides this and inherits (see the two-pass section). A
first/last frame is resampled to the render canvas itself, so those runs keep
the canvas in the key. Repeated draws at one canvas (gacha, same-canvas
refinement, chained segments of equal length and size) all hit.

Each write and restore prints a fingerprint of the payload. That is what proves
the round trip faithful, and it also showed that two identical commands encode
*different* conditioning - in F32 as well as BF16 - so the encoders are not
reproducible run to run. A cache hit therefore pins one realization rather than
merely saving time; treat "same seed, same prompt" as insufficient for a quality
A/B at one canvas until that is understood.

### Metal 4 and TensorOps paths

M5 GPUs automatically use native BF16 Metal 4/TensorOps for the DiT QKV and
attention-output projections at sequence lengths up to 2,048. The compact
Morton schedule routes Q/K/V directly into head-major attention inputs, avoids
three MPSGraph input transposes, and is byte-identical to the portable path. It
improves a complete 512x512 50-block forward by about 2% across repeated IT/US
M5 Max runs. For 2,049-3,072 rows, including 864x480, two row-offset Morton
dispatches preserve the efficient tile geometry and improve the complete
forward by about 2% in balanced runs. Still larger sequences stay on MPSGraph.
`H3_NAX=0` disables TensorOps for exact A/B diagnosis. The selection is guarded
at runtime and falls back to the unchanged portable library if compilation is
unavailable.

For production-shaped dense attention (56 heads, head_dim 128, at least 12,288
tokens), MPSGraph SDPA now interprets the existing head-major buffer as
`[56,1,sequence,128]` instead of `[1,56,sequence,128]`. The memory and mathematics
are unchanged and outputs stayed byte-identical; balanced base-model runs averaged
68.43 s versus 70.06 s per 50-block forward (about 2.3%). Other shapes keep the
original scheduling. `H3_DISABLE_HEAD_BATCH_SDPA=1` restores it, while
`H3_DIT_HEAD_BATCH_SDPA=1` forces the experiment on other shapes.
`H3_DIT_OP_PROFILE=1` reports host encode time per DiT operator;
`H3_DIT_OP_GPU_PROFILE=1` additionally submits after each operator and reports
isolated GPU/wait time (diagnostic only, not a performance configuration).

`H3_NAX=1` forces the broader native BF16 linear path. It passes the complete
50-block MLX fixture, but remains opt-in: exact-shape microbenchmarks favor its
128-row tile while full DiT runs currently favor MPSGraph scheduling. This
keeps a working NAX integration available for later quantized/fused kernels
without making a benchmark regression the default.
`H3_NAX=mlp` selects a more specialized Metal 4 path: paired FC1 gate/up
TensorOps tiles apply SwiGLU in threadgroup memory and write only the
14,336-wide activated intermediate, then FC2 also stays on TensorOps.
`H3_DISABLE_NAX_MLP=1` keeps the MPSGraph MLP in a context created this way for
same-process A/B testing. The path is deliberately opt-in because scheduling
depends on the OS GPU stack: the primary macOS 26.5.2 M5 Max gained 1.3-2.0%
in isolated real-weight MLP runs but lost about 1-3% in a complete 50-block forward,
while an otherwise identical macOS 26.5 M5 Max gained 1.4% in a same-context
forward A/B. The resulting 50-block velocities were close (1.9% video and 2.4%
audio relative L2), but not byte-identical.

### Specialized projection kernels

The narrow DiT audio/video output heads convert their small released F32
weights to BF16 once and use the Iris-derived 16x16 tiled linear directly on
BF16 activations. At the production 320-render geometry, isolated paired-head
measurements are 2.30x faster on M3 Max and 1.83x faster on M5 Max, with
relative L2 `8.64e-4`; the absolute M5 saving is about 0.6 ms per evaluated
step. Full fox and surfer sequences remained clean and measured 29.9/38.4 dB
against the F32-head renders. `H3_DIT_F32_FINAL=1` restores the close-reference
head and its extra activation buffers.
The F32 `96->5376` video and `32->5376` audio patch projections use a dedicated
16x16 cooperative tile, retaining F32 weights, inputs and accumulation while
rounding the tile result directly to BF16.
Paired production-shape measurements are 1.77x faster on M3 and 1.62-1.78x
on M5; the complete generated RGB stream is byte-identical to the scalar path.
Fusing the final cast improves the 2835-row tile itself from 2.499 to 1.734 ms
on M3 and 1.555 to 1.186 ms on M5, and removes 38.27/59.66 MiB of F32 scratch
at 512/864-class geometry. `H3_DISABLE_FUSED_PATCH_CAST=1` restores the tiled
F32 output plus standalone cast; `H3_SCALAR_PATCH=1` selects the scalar
diagnostic path.
The same tile binds its output directly into the packed hidden stream, removing
the BF16 media staging buffers and their blits. This saves another 19.13/29.83
MiB and improves the 2835-row boundary from 1.847 to 1.730 ms on M3 and 1.282
to 1.184 ms on M5. Contiguous T2VA uses byte offsets; FL2VA/Ref2VA use compact
destination-row maps so each modality remains one large dispatch. A complete
six-segment Ref2VA M5 ABBA remained byte-identical and improved 5.067 to 5.033
seconds per measured forward pair. `H3_DISABLE_FUSED_PATCH_PACK=1` restores the
staging buffers and packing blits.

### Scheduling and activation memory

The DiT core is split into ordered Metal command buffers so GPU execution
of one part overlaps CPU encoding of the next. M5 batches eight DiT blocks
per command buffer by default: on an M5 Pro that measured 19% faster at
512-class geometry and 26% faster at 864-class geometry than one buffer per
block, with bit-identical output, because the per-block case spent seconds
per evaluation encoding long sequences. Set
`H3_DIT_CONTINUE_EVERY_BLOCK=1` to restore one buffer per block, or
`H3_DIT_COMMAND_BLOCKS=N` to override the batch size (4-16 measured within a
few percent of each other; `0` emits one buffer per evaluation). Non-M5 GPUs
keep the per-block default and the validated 30/50 batch on request. The
operation order and generated bytes are unchanged by any of these settings.

The serving sampler integrates the flow ODE with a first-order Euler step.
`--sampler ab2` (or `H3_SAMPLER=ab2`) selects a second-order Adams-Bashforth
update that reuses the previous evaluation's velocity at no extra model cost.
On the 512-square, 22-frame fox test, 14-step AB2 ran 30% faster than the
20-step Euler default and matched its trajectory accuracy against a 40-step
Euler reference (18.5 versus 19.1 dB PSNR; plain 14-step Euler fell to
10.7 dB), with frame-to-frame activity closer to the reference (13.5 versus
12.0 mean absolute change). It produces a different sample and is therefore
opt-in; Euler remains the default and both solvers leave the audio stream on
the same schedule. `--shift N` (or the equivalent `--video-shift N`) overrides
the video flow sigma shift (default 12), and `--audio-shift N` sets the audio
stream's shift, previously reachable only through `H3_AUDIO_SHIFT`. Both accept
(0.5, 100) and both values enter the prepared-DiT key, so a cached DiT can
never be reused under a different schedule.

`--knots LIST` replaces the released uniform timestep grid with an explicit
descending list of `steps + 1` timesteps from 1000 down to 0, each mapped
through the video and audio shifts. Adapters that ship their own sampling
schedule need it: Pika H3 Flex records `1000,750,500,250,100,40,0` at video
shift 12 and audio shift 3 and states that generic six-step sampling is not
equivalent — through shift 12 its last two sigmas land on 0.57 and 0.33 while
the uniform grid is still at 0.86 and 0.71. Distills such as the turbo LoRAs
list no knots and assume the uniform grid, so the flag stays unset for them.
Note that this tail-heavy shape is the family that lost the low-budget grid
search above for the *base* model; the question is which adapter is being
sampled, not which grid is generically better. Without knots the builder is
value-for-value the released grid.
Fewer steps prefer a larger shift: on the 512-square fox and surfer tests,
AB2 at 12 steps with `--shift 16` measured 24.6/27.6 dB against a 40-step
reference versus 17.4/18.0 dB at the default shift, i.e. Euler-20 quality
with eight fewer evaluations; ten steps plateaus near 20 dB regardless of
shift. The second-order weight is clamped to +/-1 (`H3_AB2_CLAMP`); removing
the clamp drops the 12-step result by 1.2 dB because adjacent step-size ratios
can reach two orders of magnitude. `H3_SKIP_CACHE=<threshold>` skips a forward when the previous step moved the
video latent by less than the threshold in relative L2 norm (warmup and tail
steps never skip, at most two consecutive skips). At 512-square with AB2 it
stays safe only for one or two late skips (24.9-25.1 dB against a 40-step
reference); six or more skips collapse to about 15 dB because small latent
motion early in the schedule still hides large direction changes. It is off by
default.
`--sampler heun` (predictor-corrector with a trapezoid correction from the
next evaluation) is kept for experiments but loses to the clamped AB2:
12 steps/shift 16 measured 24.6 dB for AB2 versus 24.1 for Heun, and 14/shift
12 measured 24.1 versus 21.5. Below 12 steps the schedule needs more shift and
quality falls quickly: 10 steps/shift 20 measured 22.2 dB and 8 steps at any
shift measured about 20 dB against the 40-step reference, so 12 steps/shift 16
is the practical knee.
DiT activation buffers also follow their actual intra-block lifetimes: the QKV
projection arena is reused first for attention heads and then for the normalized
MLP input, while the current attention-output arena becomes the MLP output after
its branch has been consumed. This removes 61.25 MiB at 512-class geometry and
99.63 MiB at 864-class geometry without changing dispatches or arithmetic.
`H3_DISABLE_DIT_ACTIVATION_ALIAS=1` restores separate diagnostic buffers.
MPSGraph tensor-data wrappers for immutable DiT weights and biases are retained
with their resident buffers. This avoids rebuilding the same binding metadata
for every block and denoiser evaluation without copying tensor storage; measured
ABBA gains were 1.6% on M3 Max and 0.4-1.1% on M5 Max. Activation wrappers stay
transient because retaining them regressed the M5. The outputs remain
byte-identical, and `H3_DISABLE_GRAPH_DATA_CACHE=1` restores transient wrappers
for all tensors.
On M3/older hardware, the four MPSGraph segments in each DiT block also reuse
one `MPSCommandBuffer` wrapper for their shared underlying Metal command buffer.
Repeated thermal-balanced runs measured 1.0-1.6% faster on M3 Max; M5 measured
neutral, so it retains fresh wrappers. `H3_REUSE_MPS_COMMAND=0` or `1` overrides
the automatic selection. Results are byte-identical.
On M5, the serving Euler sampler keeps its patch-packed F32 latents and cached
BF16 velocities in Metal buffers. Each selected denoiser refresh is completed
before the next is encoded, avoiding MPSGraph back-pressure while removing all
intermediate latent/velocity readbacks and repacking. Two warm eight-run A/B
sequences measured small 0.1% and 0.3% gains with byte-identical final latents;
the path also saves roughly 16 bytes of transient host state per video-latent
element (about 136 MB at the 768p shape). M3 and older GPUs retain the CPU
sampler by default. `H3_CPU_SAMPLER=1` restores it on M5;
`H3_GPU_SAMPLER=1` selects the GPU-state path explicitly, and
`H3_GPU_SAMPLER_WINDOW=0` enables the slower unbounded encode-ahead diagnostic.

### Two-pass sampling (opt-in)

`--dump-latent PATH` writes the joint video/audio latent after denoising, and
`--init-latent PATH` starts a run from that dump instead of from pure noise.
**The dump must already carry this run's latent grid.** Upscaling a draft is
done outside the engine with the released latent upscaler (node normalization,
which rewrites the dump header to the target grid); the engine no longer
interpolates a mismatched latent, and a size mismatch fails before any weights
load. Both streams are re-noised to the schedule's first sigma with the
released forward process `x = (1 - sigma) * x0 + sigma * noise`. Re-noising is
the point: handing the model a noisy latent whose noise had been smoothed by a
resampler would give it a sample whose noise is not what that sigma means at
that resolution.

`--knots` supplies the second pass's sigma ladder. Pika H3 Flex's last two
schedule points are `--knots 100,40,0` (sigma 0.5714, 0.3333, 0 at video shift
12), which reproduces the tail of its own six-step recipe on a larger canvas.
A second pass (`--init-latent`) freezes the audio by default: the audio schedule
is zeroed so every Euler delta is zero and the dialogue recorded by the first
pass survives the refinement unchanged. No flag is needed. `--audio-frozen` is
kept as an explicit (now redundant) form for pass 2 and is rejected on a first
pass, where frozen audio with no dump to carry would stay pure noise. Pass the
new `--audio-unfrozen` to opt out and let the tail re-denoise the audio. A knot
grid starting below 1000 is rejected without `--init-latent` because there
would be nothing to re-noise. A missing or truncated dump fails before any
weight loads.

**Within a two-pass run the conditioning is the draft's, full stop.** Because
either flag marks the run as part of a pair (`--dump-latent` for the draft,
`--init-latent` for the tail), the conditioning key for both drops the
resolution, the reference media and the first/last frames and keeps only
`prompt`, `--frames` and `--reference-image-size`. The tail therefore hits even
when it is launched at another canvas and without re-passing `--ref-image` or
`--first-frame`, and it inherits the draft's reference tokens and keyframe
layout rather than drawing a second, different encoder realization of them -
which matters because the encoders are not reproducible run to run, so a
recomputed conditioning would quietly change the thing you are trying to
measure. If the tail's own flags disagree with the cached entry, the run says
so on stderr instead of pretending they matched. A refinement pass that finds no
cache entry **fails** rather than re-encoding; `H3_COND_REQUIRE_HIT=0` restores
the old behaviour of recomputing with a warning. Runs that are not part of a
pair keep the full key (canvas, media files, keyframes), so different shots
never share an entry.

One boundary survives the simplification, and it is geometric rather than
bookkeeping: a **keyframe** latent is shaped by the canvas it was encoded at
(`h3_augment_conditions` computes the span from the current canvas and rejects
`span * count != video_elements`), so an FL2VA pair using `--first-frame` or
`--last-frame` must render **both passes at the same canvas** - it now fails
with `the cached keyframe conditioning does not fit this canvas` instead of the
old opaque `cannot apply seeded condition augmentation`. A Ref2VA pair has no
such limit: its reference spans come from the cached `layout_ref` geometry, so a
draft's reference conditioning carries into a tail at another canvas.

The engine's own upscaling handoffs were removed. The old default bilinearly
resampled the dumped latent to the new canvas; at both a 1.5556x and an exact
2x ratio the tail steps rendered the interpolation structure as strokes over
fine fur, and on high-motion shots it left a translucent hair-thin strand that
no number of tail steps removed. `--refine-pixels` (a VAE decode / resample /
re-encode round trip) was a clean but soft 20.4-minute alternative, and
`--lift-rho` was a consistency correction on top of the interpolation. Neither
is in the tree anymore: use the released latent upscaler, whose node
normalization is trained together with the regenerate-refiner tail LoRA. The
table below is kept as the measurement that led to the removal.

Historical A/B for those removed handoffs, measured on the S17 shot, 480p to
768p, same seed and references. Pass 1 is Flex six steps unless the row says
otherwise; the last three rows stop pass 1 at sigma 0.923 instead (four steps
of `--knots 1000,875,750,625,500`):

| Handoff | Result | Wall (both passes) |
| --- | --- | --- |
| bilinear on the clean latent | dark strokes over fur, colour fringing on the shell | 8.8 min |
| bilinear on a clean latent, exact 2x ratio | worse strokes: the ratio is not the problem | 8.8 min |
| no resampling at all, same handoff sigma | clean: the resampler is the problem | 8.2 min |
| bilinear on a still-noisy sample (continued trajectory) | a full-frame rainbow moire | 11.5 min |
| VAE round-trip (`--refine-pixels`) | clean, but softer than native | 20.4 min |
| sigma 0.923 handoff, **one** tail step | red cast on the shell strap, flatter: not usable | 8.0 min |
| sigma 0.923 handoff, **two** tail steps | **clean and sharp, no ghost** | **9.8 min** |
| sigma 0.923 handoff, three tail steps | clean; indistinguishable from two at 1:1 | 11.2 min |
| native six steps at 768p | the reference | 11.2 min |

Profiled per-phase costs (instrumented runs): pass 1 at 864x480 is 16 s of
reference-image encoding, 15 s of text encoding, 48 s of DiT loading, **25 s per
denoise step**, 31 s of decoding. A 1344x768 tail is 38 s of reference encoding,
34 s of text encoding, 46 s of DiT loading, 80 s of decoding and about **100 s
per step** (the first measured 88 s, the second 114 s, the third 96 s; an earlier
single 7.2 min reading for the three-step arm was an outlier — it profiles at
8.2 min).

**The 768p decode's 80 s is GPU-bound, not command-encoding bound.** Read in the
serial path (`H3_VAE_PIPELINE=0`), where every tile commits through
`h3_gpu_submit` and the wait is accounted honestly, the same decode splits into
8.1 s encoding and **59.9 s waiting on the GPU**. The pipelined path reports that
same 60 s as 62 s of "encode", because `encodeToCommandBuffer` blocks on queue
backpressure while the GPU is behind and the blocked time lands in the encode
counter. The tell was the spread, not the mean: fastest 0.016 ms, slowest 42 ms
against a 9.5 ms average. **So trimming graph-encoding work — pre-transposed
weights, batching tiles — cannot recover more than the 8 s that is genuinely
CPU, and the decode's cost is real compute.**

Those figures are the BF16 path (now the default), which is what the profiled
rows above use. Benchmarked on the same grid (17x48x84 latent, 56 frames, three chunks,
interleaved twice, machine otherwise idle), the decode is **240 s in F32 and
70 s in BF16 — 3.4x** with 9.55 GiB vs 4.81 GiB Metal live, matching the
44–49 dB near-losslessness measured elsewhere. GPU-bound holds in both
precisions; F32 just multiplies the compute side by ~3.4x. **That precision
switch, not any encode-side restructuring, is the large lever on this stage**,
which is why BF16 is now the default (~44 dB PSNR vs F32) and the bit-identical
F32 reference stays selectable with `--vae-f32`.

Two consequences. First, a 768p tail costs about **3.3 minutes of
canvas-independent overhead** plus 1.7 minutes per step, so one step cannot fall
below 5.0 min and two below 6.8 min. Second, and more honestly: **repeating the
same configuration varies by up to 20%** (pass 1 measured 3.0 then 3.6 minutes),
which is larger than the gap to native. Treat two-pass as **cost-neutral against
native** (9.8–10.4 min versus 11.2) and value it for composition iteration, not
for speed.

Each pass is a separate process, so it is a complete generation pipeline with a
preseeded latent — nothing is shared with pass 1 except the dump. Holding that
state in one process instead removes the DiT load and LoRA merge (46 s) and, if
pass 1 does not need to be reviewed as video, its decode (31 s). It does **not**
remove the ~74 s of reference-image, vision and text encoding, because those are
bound to the render canvas, not to the process: reference images are resampled
to the target area and the text sequence grows with the vision spans. Only when
the references are small enough that `h3_reference_image_canvas` clamps their
scale to 1.0 at both canvases is that encoding genuinely canvas-independent —
verified byte-for-byte with 640x640 refs — and in that case a single process
could reuse it too. That reuse needs a layout rebuild that keeps the weight store
resident, since `h3_dit` currently prepares one canvas per instance.

The mechanism, settled by correlating each result's high-pass against the same
base lanczos-upscaled to the target canvas (after an FFT shift search, which
always returned zero offset and 0.95 luminance correlation): **the tail steps
re-invent all texture at every sigma above zero — high-frequency correlation with
the lifted base measured 0.003 to 0.014 — while the composition transfers at
0.95.** A handoff at mid sigma is therefore a superposition of where the lift put
the subject and where the model puts it, which is what the doubled glasses and
doubled heads look like. Lowering the sigma makes it worse, not better.

So two-pass buys **composition control, not detail**. Stop pass 1 high in the
schedule and it inherits composition only, cleanly; stop it low and it tries to
inherit detail and ghosts instead:

The surviving recipe is a draft at 672x384, an exact 2x **node lift** with the
released latent upscaler (which rewrites the dump header to the target grid),
then **two** tail steps at 1344x768 with the pika + regenerate-refiner merged
LoRA and `--token-reduction`. The upscaler and that refiner are trained as a
pair; the refiner belongs to the refinement pass only - on a full-step pass it
changes the shot. The measurements that settled two steps plus token reduction
are in the `h3-longtake-chaining` skill's default recipe.

```
h3 ... --lora pika_h3_flex_ref2va_comfy_bf16.safetensors --steps 4 --shift 12 \
       --audio-shift 3 --knots 1000,875,750,625,500 --width 672 --height 384 \
       --dump-latent /tmp/seed.latent
python3 tools/latent_lift_2d.py /tmp/seed.latent \
       -o /tmp/seed.lifted.latent    # node mode, exact 2x, header rewritten
h3 ... --lora pika_flex_plus_regenerate_r16.safetensors --steps 2 --shift 12 \
       --audio-shift 3 --knots 500,125,0 --init-latent /tmp/seed.lifted.latent \
       --token-reduction --width 1344 --height 768
```

`--audio-frozen` is implied by `--init-latent`; add `--audio-unfrozen` only if
the tail should re-denoise the audio instead.

The tail needs no `--ref-image` or `--first-frame` repeated on its command line:
it inherits the draft's conditioning, including its reference tokens.

The default lift is the author's `2d_conv_v1` release (2026-11-10, 182M params,
full 1.1-4.0x coverage, 6 sharpness tiers), wired as `tools/latent_lift_2d.py`
with the same CLI as the skill's 3D `latent_lift.py`; the console runs it
between pass 1 and the tail. At exact 2x the two networks deliver equivalently
(2026-11-18 A/B on one draft: SSIM 0.957 between arms, head-crop LapVar 101.5 vs
97.5, lift 2.7s vs 8.7s), and the 2D net is the community-validated direction
for fractional lifts (its author's 36-scale bench: ~80% MSE reduction vs
trilinear below 1.5x where the 3D net manages 28%). The 3D checkpoint remains
reachable via `H3_LIFT_SCRIPT`. The single-pass `--draft-steps` handoff now also
accepts that 2D checkpoint through `--latent-upscaler`; use it for any draft
canvas that is not exactly half of the delivery canvas. The 3D checkpoint stays
accepted only for an exact 2x lift. The in-engine 2D CPU and Metal paths are
numerically aligned with the author's Python node, but an end-to-end video A/B
of the one-pass fractional handoff has not been recorded yet.

Two tail steps are enough at sigma 0.923 even though one step from sigma 0.333
smears: the model's velocity is well conditioned for a large jump in the
structure regime and badly conditioned for one in the detail regime. The saving
is inside the noise floor of repeated runs, because the 768p fixed cost is paid
either way; the win is that reviewing a composition costs 3.0-3.6 minutes per
attempt instead of 11.2, and only the chosen draft pays the tail.

The SelfLift handoff was tried and removed. It keeps pass 1's sample at its own
sigma instead of projecting it clean, and lets pass 2 consume it verbatim instead
of re-noising, so both passes share one noise realisation. It worked numerically,
but with the bilinear lift it measures worse than re-noising: bilinearly
resampling a noise field correlates it, and the model renders that correlation as
content — a full-frame rainbow moire at 11.5 min. A partial pass therefore always
projects the clean endpoint it predicts at its stop sigma, and every second pass
re-noises. Nothing in the tree carries that opt-out anymore. The bilinear
lift, the consistency-lift correction (`--lift-rho`) and `--refine-pixels` were
removed from the engine too: a mismatched dump now fails instead of being
interpolated.

What did pay off is the solver: `--sampler renoise` beat Euler on every grid
tested, and the released Flex ladder is
`--knots 1000,750,500,250,100,40,0` (matching the official ComfyUI
`ManualSigmas` to six decimals) — a grid is only valid together with its
solver.

### Canvas beyond 768p (opt-in)

The released package documents 480p/768p as the local output range, and
`H3_MAX_PIXELS` enforces that ceiling. `--oversize` (or `H3_CANVAS_LIMIT=<pixels>`)
raises it to four times the released count. Measured at 1920x1088, 39 frames,
six steps: it runs without hitting the memory wall in 17.2 minutes, but the
extra pixels are not backed by extra detail — texture scale grows with the
canvas instead of resolving more, and the 1:1 crops are softer than a native
768p frame. Treat it as a framing/compositing escape hatch, not a quality path.

### Draft steps, Sol-Attn, resident server, native MP4 (mmh3 ports)

Four ideas ported from the mmh3 reference implementation (see
`outputs/mmh3_port_plan.md` for the plan and `outputs/mmh3_assessment.md` for
the original evaluation). Each is independent and off by default.

**Draft steps** (`--draft-steps N`, one pass): the first N denoise steps run on
a draft canvas, a latent upscaler enlarges the latent to the delivery grid, and
the remaining steps finish at full size in the same run — no second sampling
pass, no `--dump-latent`/`--init-latent` round trip. By default the draft canvas
is half of the delivery canvas; pass `--draft-width W --draft-height H` (both
multiples of 32, both strictly smaller than delivery) for a fractional lift.
With the 2D checkpoint, `--draft-sharpness N` selects tiers 1..6 (default 1,
softest/most faithful; 6 sharpest); it is ignored by the 3D path.
Ref2VA image, video and audio references are supported in this single-pass
route. Their conditioning is encoded once at the source/reference geometry and
reused when the target video span moves to the delivery canvas; only the target
latent is enlarged. First/last-frame keyframes remain unsupported with draft
steps.
The step estimate becomes the upscaled latent: `x0 = x + sigma * v` at the last
draft step, enlarged, then re-noised to the next sigma on the full canvas. Give
`--latent-upscaler PATH` the 2D-conv checkpoint for a fractional lift, or the
released 3D-conv checkpoint for the exact 2x default; without it the route falls
back to bilinear enlargement, which leaves a soft residual visible as ghosting.
The
schedule runs once: the tail reads rows of the same precomputed AdaLN table
through a slice view, so the full canvas costs only a re-layout, and the
convolutions run fp16 on the tensor cores (`H3_CONV3D_F32=1` restores fp32).
Order matters: draft steps cost about 0.5 s per step at 384x224 plus the
enlargement, so they only pay off when the saved tail time outweighs them —
on 768x448 with a warm AdaLN cache, a 2-step draft came out neutral, and the
route is worth testing rather than assumed. Diagnostics: `H3_DRAFT_DEBUG=1`
prints the estimate/sigma bookkeeping, `H3_DRAFT_DUMP=<dir>` writes the
pre-enlarge latent, `H3_UPSCALER_TRACE=1` prints per-layer stats, and
`H3_UPSCALER_NO_STANDARDIZE=1` skips the checkpoint's input standardization.

PDD head banks are preserved when draft-step passes slice the original trained
grid. For short second-pass refinement tails, `H3_PDD_HEAD_STEPS=N` is an
experimental opt-in: it prepares the legal N-block bank and selects a head by
each tail sigma instead of falling back to the released single head. If the
sampler uses another flow shift, the sigma is mapped back into the adapter's
trained shift before selection. The default is unchanged; a two-step tail still
ignores the bank unless this override is set.

**Sol-Attn** (`--attention sol`): ported sparse attention. Keys pool into
64-token blocks, each query block routes to a neighbor tile when its max
pooled score exceeds `tau * sqrt(spread) * log2_scale` (sink blocks and the
two adjacent tiles always stay exact); skipped tiles collapse into a weighted
tail. Below 12,288 video tokens it stays dense (`H3_SPARSE_MIN_TOKENS` moves
the threshold). The GPU bf16 kernel matches the reference's f64 oracle in
`outputs/mmh3_ref/crates/mmh3-core/examples/sparse_ref.rs`: at 498 tokens /
8 heads, routed fraction 0.7480 both sides, worst sample difference 0.002
(`tests/test_sparse.c` regenerates the case: `./h3_sparse_test gen CASE`,
`cargo run --release -p mmh3-core --example sparse_ref -- CASE REF`,
`./h3_sparse_test check CASE REF`). The routed fraction counts key tiles that
stay exact; the rest merge into the tail. Q/K/V are read through a layout-aware
index, so both the int8 / NAX head-major path (the production default) and the
row-major path work; the attention output stays row-major for the following
int8 projection. A large-canvas gate (`tests/test_sparse_big.c`,
`make h3_sparse_big_test`) checkpoints both layouts at 22,290 tokens / 56 heads:
mean |sparse − dense| ≈ 0.00027 with 0/159,774,720 samples off by more than
0.1 whichever layout the synthetic Q/K/V use. `H3_SPARSE_LAYOUT_DEBUG=1` prints
the layout recorded in the plan and the GPU's pending QKV flag.
Calibration matters more than the
kernel: at the reference default `--sparse-tau 1.3` on a small real canvas the
real attention distribution is flatter than the synthetic case, so most queries
fold into the tail and pooling buys little there. (Historical "0% exact" readings here were the unflushed
stats artifact described below.) At
`--sparse-tau 0.5` about half the rows hold ~48% exact tiles. `--sparse-start
N` keeps the first N denoise steps dense and sparsifies from step N (0-based),
and `H3_SPARSE_STATS=1`
prints the per-step routed fraction. The stats read now flushes the open
command buffer first (`h3_gpu_submit`): `h3_gpu_tensor_read_f32` is a plain
memcpy, so earlier unflushed reads lagged one step and showed 0% on the first
sparse step — historical "0% exact / first-step collapse" figures are that
artifact, not model behavior; flushed reads show nonzero routing on every
sparse step. On a real 1344x768 / 73-frame canvas the
head-major fix turned the default path from corrupt block-noise into an
identifiable image (PSNR vs dense 11.7 dB -> 16.3 dB at tau 1.3), but heavy
tail collapsing still costs quality and time; see `outputs/sparse73/REPORT.md`.
`--sparse-mass entropy` replaces a tail tile's `log|B|` mass with the within-tile
log-sum-exp at the pooled key: the one Spark-Attn tail variant that survived a
real-tensor comparison, kept opt-in because its gain sits inside run-to-run
variance. `H3_SPARSE_DUMP_QKV=<dir>` plus `H3_SPARSE_DUMP_AT=block:step,...`
writes the post-RoPE Q/K/V the sparse path actually consumed (one capture per
spec, so classifier-free guidance's second pass cannot overwrite the sample a
`H3_SPARSE_DUMP_MASS` table refers to); `H3_SPARSE_DIAG=1` reports the sparse
attention error against a dense SDPA reference, and `H3_SPARSE_DIAG_AT=block:step,...`
restricts that reference to a few blocks so a 17k-token production canvas does
not pay for a dense pass at every layer and step. `outputs/spark_full/reference.py` scores
tail and layout variants against dense attention on those tensors, and
`outputs/spark_full/VERDICT.md` records why Spark's weighted-K/V tails are
measured and not shipped. `--sparse-reblock` remains an opt-in quality layout:
its permutation and full-route equivalence are verified, and the current
stride-4 / five-iteration two-tree build is 77.5 ms versus 94.1 ms for the older
stride-2 / three-iteration setting on 3211-token QKV (−17.6%). On a 17,323-token
production canvas the full run changed only from 4m38s to 4m37s, so Reblock is
not a default speedup. `--sparse-tail-query` enables Spark/ComfyUI's per-query
pooled-key tail: on the 3211-token Reblock replay it lowers mean |sparse-dense|
from 0.079419 to 0.070576. The matched 768x1344 / 22-frame / 6-step production
A/B measured +2.34 s (+1.24%) whole-process wall and +1.56 s (+1.41%) denoise
versus Sol's legacy tail; a 17,380-token real-QKV replay measured 469.5 -> 533.0
ms/step (+13.5%) for Reblock + routing + attention. Rendered tail-vs-Sol MAD was
only 0.214/255 and did not rescue the tested Sol recipe's collapsed output
(PSNR 10.83 dB vs dense), so query-tail remains opt-in and is not a quality fix.
Subsequent kernel work removed redundant Top-K reduction arithmetic, specialized
legacy/query-tail attention, and converted query-tail K/V to BF16 once per sparse
call instead of once per query tile. Routes and outputs stayed bit-identical; on a
17,398-token production-shaped synthetic replay, query-tail attention plus cast fell
from 284.54 to 243.60 ms for Sol (−14.4%) and 305.81 to 242.26 ms for Spark (−20.8%),
without increasing sparsity or changing Reblock. See `outputs/spark_full/VERDICT.md`
section 16.
The full-sparse Top-K 0.1 + Reblock recipe is not production-safe on this canvas;
dense remains the default. See `outputs/spark_full/e2e_query_tail/report.md` and
`outputs/spark_full/VERDICT.md` section 11. `H3_REBLOCK_STRIDE=1` restores the
exhaustive, bit-identical layout; `H3_REBLOCK_Q_REUSE_K=1` builds only the K/V tree
and shares its permutation
with Q (Spark's shipped `q_reuse_k`, ~37% faster to build but 15.7–29.5% higher
attention error on the 17,323-token replay). The engine now frees Reblock buffers
on canvas changes and shutdown.

The sparse attention kernel is a one-pass bf16 `simdgroup_matrix` MMA that mirrors
mmh3's `mpp_sparse_attention_128`
(online-softmax output in plain registers, bf16 P@V, direct V loads). It is the
only sparse path: the original scalar kernel (a +41% regression vs dense) and
the f32×f32 two-pass kernel were removed, so `--attention sol` needs no env
flag. It passes the f64 oracle and both large-canvas layout gates (structured
mean |sparse−dense| ≈ 0.000009 with head 55 clean, random ≈ 0.000271, 0
outliers); an earlier garbled-frame bug was a missing head-major head offset,
now fixed and verified on real frames. It is the speed lever: isolated
full-chain 762 ms vs dense SDPA 1950 ms (2.5×) at 22,290 tokens / 56 heads, and
a real 1344×768 / 73-frame / 4-step denoise of 433–451 s vs dense 490–574 s
(1.13–1.27× across matched thermal pairs; bit-identical across runs). The fixed
pool/center/route overhead is only ~13 ms (<2%), so route reuse/fusion is not
the lever. The dense default is untouched; if the GPU cannot field a 256-thread
threadgroup the sparse dispatch fails with an error rather than silently
falling back to a slower kernel. Quality at tau 1.3 is still ~12.5 dB PSNR vs
dense (the pooled-tail cost, a separate quality line); the quality/speed sweet
spot is `--sparse-start 2 --sparse-tau 2.5` (dense first half of a 4-step
schedule). See
`outputs/sparse73/OPTIMIZATION.md`.

**Spark-style fixed budget** (`--sparse-topk 0.1`, requires `--attention sol`):
replaces Sol-Attn's `tau * std` score threshold with a fixed Top-K budget.
Each (head, query tile) routes `ceil(ratio * tiles)` key tiles by pooled score,
bisected over the threadgroup scores (12 steps); the sink prefix, self ±1 and
dense query rows stay exact outside the budget. This addresses tau's failure
mode on flat early attention, where few tiles clear the threshold and the run
collapses towards dense cost. The original `h3_sol_route_f32` is untouched;
`h3_topk_route_f32` shares the same routes/counts/tails contract and attention
kernel, so `ratio=0` is bit-identical to the tau path. At 22,290 tokens / 56
heads the routed fraction is 0.0686 / 0.1172 / 0.2173 / 0.3174 for ratios
0.05 / 0.10 / 0.20 / 0.30 (a constant ~0.017 static baseline), and full-chain
attention at 0.10 measures 472 ms versus 472 ms for tau 1.30 — the budget buys
predictability, not a faster kernel on uniform synthetic data. The serve API
accepts `sparse-topk` as well. `--sparse-topk-blocks N` overrides the ratio with
a fixed score-driven tile count (zero keeps the ratio); at 3211 tokens, six fixed
blocks match `--sparse-topk 0.1` byte for byte because both select
`ceil(0.1 * 51)`. Sparse attention now automatically writes the layout consumed
by the following int8 head-major output projection when the engine's layout
prerequisites hold. This is a correctness requirement, not an opt-in speed mode:
the former row-major default transposed heads and tokens at the projection
boundary and collapsed 56-frame Pika Flex renders. `--sparse-output-head-major`
and the matching serve field remain accepted as compatibility flags; no
in-situ speedup is claimed. The serve API accepts `sparse-topk-blocks`,
`sparse-tail-query`, `sparse-output-head-major`, `sparse-reblock`, and
`sparse-mass` too. Gate: `./h3_sparse_test topk CASE 0.10`, or
`H3_SPARSE_TOPK_TEST=0.10 ./h3_sparse_big_test`.

**Resident server** (`h3 serve -d MODEL_DIR`): loads the model once and answers
HTTP jobs serially on `127.0.0.1` (default port 8718, `--port N`). Endpoints:
`GET /v1/status` (loaded, jobs, last output, last error), `POST /v1/generate`
(a flat JSON object mirroring the CLI flags — `prompt`, `width`, `height`,
`frames`, `steps`, `seed`, `draft_steps`, `attention`, `lora`, ... — one job
per request), `POST /v1/unload` (drop the weights now), `POST /v1/load`
(switch or reload a checkpoint). The DiT prepared state is keyed by
conditioning shape rather than prompt, so a second job with a different
prompt skips the ~12 s weight residency and only re-runs the token refiner;
measured on this machine, job 2 was ~21 s faster than a cold load.
`--idle-unload SECONDS` (default 300) frees everything after idle time;
the server prints nothing per request unless `H3_SERVE_DEBUG=1`.

**Native MP4** (`--native-mp4` or `H3_NATIVE_MP4=1`): encodes H.264 + AAC
with AVAssetWriter/VideoToolbox instead of shelling out to ffmpeg. Any muxer
failure is reported by string and the run falls back to the ffmpeg writer, so
the native path cannot hold a finished generation hostage. The two tracks are
fed through `requestMediaDataWhenReadyOnQueue` because a CLI process has no
run loop; `H3_MUX_DEBUG=1` prints the writer status transitions.

### Checkpoint layout and media pipeline

The released checkpoint stores DiT QKV rows interleaved per attention head.
Native Metal consumes that layout directly in the fused QK-normalization/RoPE
kernel, avoiding a checkpoint transpose and extra RAM. The earlier identity
interpretation was the cause of the noisy diagnostic outputs.

The public generation path decodes the joint audio latent with a streamed native
BigVGAN/AudioVAE and writes synchronized H.264 plus 32 kHz stereo AAC. The native
waveform agrees with the corrected MLX oracle to relative L2 `6.94e-5`.
`--first-frame`, `--last-frame`, and their combination use the released visual
VAE encoder, Qwen3-VL vision tower and three-deepstack multimodal presentation,
0.999 condition augmentation, and fixed condition rows in the native DiT. The
first image is stretched to the target canvas; the last image is aspect-cover
scaled and center cropped, matching the reference implementation. `--ref-image`
selects the distinct Ref2VA transformer, preserves ordered `<Picture N>`
presentation, and uses the released down-only aspect-preserving reference canvas.
`--ref-silent-video` additionally performs bounded 24 fps decoding, the visual
VAE's causal `ceil(T/4)` compression, two-frame Qwen sampling, and timestamped
`<Video N>` presentation. `--ref-video` preserves an embedded soundtrack,
`--ref-video-audio VIDEO AUDIO` supplies an explicit replacement, and
`--ref-audio` appends an ordered standalone clip. Reference audio is decoded as
32 kHz stereo F32, encoded by the native AudioVAE posterior-mean path, mixed as
0.999 clean latent plus 0.001 seeded noise, pinned to the audio condition
timestep 1.0, and packed as width-32 rows on the same rotary timeline as visual
references. Audio inputs are 2-15 seconds, at most three are
accepted, their total decoded duration is capped at 15 seconds, and a standalone
audio reference must be combined with an image or video reference.

The native audio encoder matches the corrected MLX oracle at relative L2
`3.59e-6` on a real two-second stereo fixture. The correction is important: the
original MLX reshape interleaved left/right samples, whereas the official
PyTorch/SGLang path folds intact stereo channels into the batch dimension. On
the 128 GB M5 Max, clean end-to-end image+audio and embedded-video+audio renders
completed in 74.58 and 76.99 seconds respectively, each with about a 40.1 GB
peak physical footprint and zero swaps.

### Profiling and diagnostic paths

`--profile` reports each Metal-backed phase separately: wall time, CPU-side
command encoding, complete commit-to-fence wait, root-command GPU timestamps,
peak live tensor storage, cumulative allocation, and dispatch counts. The wait
measurement is the complete command turnaround; the root GPU timestamp alone
can omit child buffers scheduled internally by MPSGraph and is labeled
accordingly.

The DiT fast path evaluates each BF16 `fc1 -> SwiGLU -> fc2` block as one cached
graph, avoiding separate graph boundaries and persistent intermediate tensors.
Set `H3_DISABLE_FUSED_MLP=1` to retain the close-reference operation boundaries
for numerical diagnosis.

On supported M5 Metal 4 TensorOps hardware, the native int8 MLP engine is the
default. It dynamically quantizes activations, uses per-output-channel weight
scales, and gives the sensitive FC2 input one scale per 1,024 channels.
The selected FC2 kernel keeps scaled partial products in private cooperative
fragments instead of repeatedly spilling a 32 KiB threadgroup tile. For the
14,336-to-5,376 FC2 shape it uses a 128x256 tile with sixteen SIMD groups; this
is byte-identical to the 128x64 kernel. In a fixed 1344x768 / 56-frame,
25-layer forward A/B with a synthetic 76-row text fixture and twelve alternating
runs it reduced mean forward time from 43.795 to 42.772 seconds (2.34%); a
50-layer 512x512 / 22-frame A/B measured 4.007 to 3.943 seconds (1.60%). Set
`H3_DISABLE_INT8_GROUP_FC2_LOCAL256=1` to restore the narrower tile for
diagnosis. A fixed 50-layer, 19-transition 512x512 render measured 36.30
seconds with BF16 MPS and 25.80 seconds with int8 on M5 Max. Beginning, middle,
and final decoded frames retained the same subject, composition, and motion;
small edge and fur details can differ. The current diagnostic implementation retains both BF16 and int8
MLP weights only when an A/B diagnostic requests them. Normal int8 loading
releases each block's BF16 FC1/FC2 buffers after their submitted quantization
finishes, reducing measured peak tensor storage to 25.9 GiB from the BF16
path's 36.4 GiB. Runtime weight quantization still adds startup time.

The fastest M5 path also quantizes each DiT QKV projection and writes its
Q/K/V tiles directly in head-major attention layout before the existing Q/K
normalization and RoPE kernel. In a fixed 50-layer, 19-transition 512x512
render this reduced denoising again, from 25.80 to 19.32 seconds. Sampled
beginning, middle, and final frames remained a coherent detailed fox walking
through snow; quantized attention can change framing and fine detail. Use
`--use-slower-bf16-qkv` for the close-reference BF16 projection. Normal int8
loading releases the redundant BF16 QKV weights after quantization.

The following attention-output projection is int8 as well on the default M5
path. Crossed same-model tests improve a complete forward by another 4.5-5.5%
at 512 and 864. A decoded fox render remained clean and closely matched the
int8-QKV-only composition; its thermally hot denoise measured 19.18 seconds.
Use `--use-slower-bf16-attention-output` to retain that projection in BF16.

On that int8 path, SDPA now leaves its result in native
`[head,row,dimension]` order. A specialized 256-thread kernel gathers and
quantizes each H3 row directly into the projection's row-major int8 buffer,
eliminating the intervening full-width BF16 transpose without changing any
output byte. Thermally controlled crossed runs improve complete 512 and 864
forwards by roughly 0.2-1.2%. Use
`--use-slower-row-major-attention-output` to restore the explicit BF16
row-major SDPA output and ordinary quantizer.

The M5 path also folds QKV and MLP activation quantization into the preceding
gated AdaLN kernel. This removes 99 standalone quantizer dispatches per
50-layer forward while preserving the previous output bytes, improving crossed
512/864 measurements by about 0.3-0.6%. Use
`--use-slower-unfused-int8-inputs` to restore the standalone quantizers.

The fused gated-AdaLN path loads its full 5,376-wide H3 rows as BF16x4 vectors
and writes int8x4. It stages the rounded values locally before computing the
original per-thread RMS sequence, so the reduction tree and every output byte
remain unchanged. Crossed measurements save roughly another 0.1-0.5%. The
existing `--use-slower-unfused-int8-inputs` option retains the portable scalar
and standalone-quantizer fallback.

Q/K RMS normalization and RoPE are performed inside the int8 QKV projection
tile as well. The fused epilogue is byte-identical and improves complete
forwards by 2.1-3.2% at 512 and 1.0-1.8% at 864 in crossed M5 measurements.
Use `--use-slower-unfused-qkv-rope` to restore the separate Q/K kernel.

That epilogue processes four adjacent Q/K dimensions per work item with
BF16x4 loads and stores. The per-element arithmetic and BF16 rounding order are
unchanged, while crossed cool-state measurements improve complete forwards by
about 0.4-1.0% at both 512 and 864. The same
`--use-slower-unfused-qkv-rope` option restores the scalar standalone path.

At up to 2,048 rows, the exact RMS loop uses BF16x4 loads followed by four
explicit ordered FMAs. This preserves every output bit and improves 512-class
forwards by another 0.5-0.6%; larger shapes retain scalar loads because the two
forms tie there. Use `--use-slower-scalar-qkv-rms` to force scalar loads.

The int8 attention-output projection caches its 128 row and column scales in
1 KiB of threadgroup memory instead of rereading them for every cooperative
fragment element. Above 2,048 rows the fused QKV kernel uses the same idea and
then recycles that storage for inverse RMS values; smaller QKV shapes retain
direct loads because the two forms tie there. Both are byte-identical and
improve complete forwards by about 0.2-0.7% where selected. Use
`--use-slower-uncached-int8-scales` to restore direct device-scale loads.

For sequences of at most 2,048 rows, the H3 attention-output projection also
compiles its 7,168-by-5,376 shape into the TensorOps kernel. The result remains
byte-identical while saving about 0.2-0.8% in crossed complete 512-forward
measurements. Larger sequences retain the dynamic-shape kernel because the
specialization regresses there. `--use-slower-uncached-int8-scales` restores
the general dynamic, direct-scale-load implementation.

FC1 also uses an H3-specialized, compile-time 5,376-wide TensorOps loop. It is
byte-identical to the generic loop and saves about 0.1-0.4% in crossed complete
forwards. Use `--use-slower-dynamic-fc1-k` to restore the runtime-bound loop.

```sh
./h3 --profile -d ./MiniMax-H3 \
  -p "A red fox walks through fresh snow." \
  --width 512 --height 512 --frames 22 --steps 20 \
  --layers 50 --reuse 1 -o outputs/fox-int8.mp4
```

Use `--use-slower-bf16-mlp` to force the portable close-reference MPS/BF16 MLP
path for numerical comparison. Older Metal hardware selects that path
automatically when the required native TensorOps kernels are unavailable.
For FC2 activation quantization, sequences of at most 2,048 rows use an exact
128-thread reduction. Each thread retains its eight BF16 input values while
computing the group maximum, avoiding a second device-memory read when it emits
the int8 values; crossed M5 measurements improved complete 512 forwards by
about 0.2-0.8% without changing any output byte. Larger sequences retain the
measured 256-thread kernel. `--use-slower-grouped-quantizer` forces the latter
at every size for A/B comparison.

FC2 W8A8 uses an experimental normalized block-128 Hadamard rotation by default.
It transforms BF16 FC2 weights before quantization and fuses the matching
transform into the 1,024-channel activation quantizer. Set
`H3_INT8_HADAMARD=0` to restore the previous unrotated baseline; rotated and
unrotated weights use separate cache variants. In a three-forward 1344x768 latent A/B it reduced video relL2
from 3.84% to 3.57% and audio relL2 from 9.40% to 8.03% with unchanged forward
time. A 480p/56-frame PDD8 render improved PSNR/SSIM against the BF16 projection
reference from 28.27 dB / 0.9298 to 29.27 dB / 0.9393. FC2 rotation is now the
default. `H3_INT8_HADAMARD_QKV=1` enables a separate QKV block-128 prototype;
it improved three-forward video relL2 from 3.57% to 3.40% but worsened audio
from 8.03% to 9.52% with +0.83% forward time, so QKV rotation remains opt-in.
Attention-output rotation is not implemented. See
`outputs/hadamard_ab/report.md`.

The native baseline targets the original `FL2VA/` and `Ref2VA/` checkpoint
trees. Model phases are loaded and released separately so the 33B transformer,
Qwen encoder, and decoders never have to coexist in unified memory.

## Experimental sparse attention

Dense attention remains the default. Sol/Spark-style routing is opt-in through
`--attention sol`, `--sparse-topk R`, optional `--sparse-reblock`, and optional
`--sparse-tail-query`. These paths are experimental and are not production
quality presets.

A full-budget request (`--sparse-topk 1.0`, or a fixed block budget covering all
tiles) now dispatches directly to dense SDPA. Routing every tile through the
sparse kernel has no speed or memory benefit, and its tile-wise online softmax
rounds differently from dense SDPA. The dense dispatch provides a reliable
exact-reference mode; partial-budget routing and all defaults are unchanged.

The 56-frame, 1344x768, six-step Singularity + Pika Flex validation initially
found that every Top-K 0.2 variant collapsed to a flat gray/brown field. The
root cause was an output-layout mismatch: sparse attention wrote
`[token,head,dim]` while the following int8 projection read `[head,token,dim]`.
The engine now matches those layouts automatically. With head-major output,
LapVar rises from about 51 to 425 (dense 408), the scene is restored, and the
automatic and explicit-layout runs are byte-identical on all 56 frames. The
no-statistics explicit-layout run took 350.30 s versus dense's 395.72 s, with
denoise at 247.72 s versus 300.73 s; sampled PSNR versus dense is 19.94 dB, so
this remains a non-exact experimental approximation rather than a dense
replacement. The full-budget dense-dispatch control matches dense byte-for-byte
on all 56 frames. See
[`outputs/spark_full/VERDICT.md`](outputs/spark_full/VERDICT.md) and the
[reproducible report](outputs/spark_full/e2e_spark_long/flex56/report.md) for
timings, quality metrics, and scope limits. This is an h3.c Spark-style path,
not a complete reproduction of upstream Spark-H3.
