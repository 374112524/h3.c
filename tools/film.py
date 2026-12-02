#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One-command long-take pipeline: segments -> tail refs -> stitch -> superres -> FRC -> QC.

The pieces already exist; this module only wires them in the order the
long-take workflow needs. Nothing here reimplements a generator or a scaler.

Default behavior is AI-reviewed chaining: generate the first missing segment,
write a machine-readable review request, then stop. The AI reviewer inspects
the video/tail/ASR and writes {"verdict":"pass"}; the next run reuses approved
segments and continues. Pass --review-cmd to run that reviewer automatically.
Existing segments are reused. --batch skips review and is for tests only.

    python3 tools/film.py plan.yaml --dry-run
    python3 tools/film.py plan.json          # 生成第一段缺失素材，写 AI 审查请求后停下
    python3 tools/film.py plan.json          # AI 写 verdict=pass 后重跑，复用已审段续下一段
    python3 tools/film.py plan.json --review-cmd 'python review_segment.py'  # 全自动 AI 审片
    python3 tools/film.py plan.json --batch  # 跳过审片，仅用于测试

Plan format (JSON or minimal YAML via json-compatible syntax):
{
  "name": "my-film",
  "canvas": [1344, 768],          # delivery canvas (WxH)
  "route": "expand" | "superres",   # expand = 一次生成内部扩画布
  "segments": [
    {"id": "S01", "prompt_file": "prompts/S01.txt", "frames": 124,
     "seed": 4001, "role": "fl2va", "refs": ["refs/characterA.png"]},
    ...
  ],
  "stitch": {"xfade": 1},
  "superres": {"scale": 4, "out_size": [1440, 2560]},   # route=superres
  "frc": {"target_fps": 120},                            # optional
  "qc": true
}
"""
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import h3render                                    # noqa: E402

FFMPEG = os.environ.get("H3_FFMPEG", "/opt/homebrew/bin/ffmpeg")
WORK = Path(os.environ.get("H3_FILM_WORK", str(REPO / "outputs" / "film")))


def _run(argv, dry=False, cwd=None, log=None):
    printable = " ".join(str(a) for a in argv)
    print("  " + printable, flush=True)
    if dry:
        return 0
    if log:
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a") as sink:
            sink.write(printable + "\n")
    rc = subprocess.run([str(a) for a in argv], cwd=cwd or REPO).returncode
    if rc:
        raise SystemExit("step failed (%d): %s" % (rc, printable))
    return rc


def _tail_video(frames_dir, dest, fps=24, tail=5, dry=False):
    """Take the last N PPM frames into a silent 24fps mp4 for ref-silent-video."""
    ppm = sorted(Path(frames_dir).glob("frame-*.ppm"))
    if not ppm:
        raise SystemExit("no PPM frames in %s (need --frames-dir)" % frames_dir)
    start = max(0, len(ppm) - tail)
    cmd = [FFMPEG, "-y", "-v", "error",
           "-start_number", str(start),
           "-i", str(Path(frames_dir) / "frame-%04d.ppm"),
           "-frames:v", str(tail), "-r", str(fps),
           "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
           "-an", str(dest)]
    _run(cmd, dry=dry)


def _review_path(work, sid):
    return work / ("%s_ai_review.json" % sid)


def _write_review_request(work, sid, video, frames_dir, tail_ref, prompt):
    path = _review_path(work, sid)
    request = {
        "segment": sid,
        "video": str(video),
        "frames_dir": str(frames_dir),
        "tail_ref": str(tail_ref),
        "prompt": prompt,
        "required": ["composition", "identity", "artifacts", "dialogue", "tail_frame"],
        "result_path": str(path),
        "reviewer": "ai",
    }
    path.write_text(json.dumps(request, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _review_verdict(path):
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data.get("verdict")


def _stitch(segments, out, xfade=1, dry=False):
    """Concatenate segment mp4s with a short crossfade using ffmpeg's xfade."""
    if len(segments) == 1:
        _run([FFMPEG, "-y", "-v", "error", "-i", segments[0],
              "-c", "copy", str(out)], dry=dry)
        return out
    cmd = [FFMPEG, "-y", "-v", "error"]
    for path in segments:
        cmd += ["-i", str(path)]
    # build a filter chain: [0][1]xfade=... [v01]; [v01][2]xfade... 
    parts, label, offset = [], "0:v", 0.0
    durations = []
    for path in segments:
        if dry:
            durations.append(10.0)
            continue
        proc = subprocess.run(
            [FFMPEG, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", str(path)],
            capture_output=True, text=True, check=True)
        durations.append(float(proc.stdout.strip()))
    for i in range(1, len(segments)):
        nxt = "v%02d" % i
        offset = max(0.0, sum(durations[:i]) - xfade * i)
        parts.append("[%s][%d:v]xfade=transition=fade:duration=%d:offset=%.3f[%s]" %
                     (label, i, xfade, offset, nxt))
        label = nxt
    cmd += ["-filter_complex", ";".join(parts), "-map", "[%s]" % label,
            "-c:v", "libx264", "-crf", "17", "-preset", "slow",
            "-pix_fmt", "yuv420p", "-an", str(out)]
    _run(cmd, dry=dry)
    return out


def execute(plan, dry=False, batch=False, review_cmd=None):
    work = WORK / plan.get("name", "film")
    work.mkdir(parents=True, exist_ok=True)
    canvas = plan.get("canvas", [1344, 768])
    route = plan.get("route", "expand")
    segs = plan.get("segments", [])
    if not segs:
        raise SystemExit("plan has no segments")
    log = work / "pipeline.log"

    mode = "batch-no-review" if batch else ("ai-review-auto" if review_cmd else "ai-review")
    print("== film: %d segments, route=%s, canvas=%s, mode=%s ==" %
          (len(segs), route, "x".join(map(str, canvas)), mode))
    outputs, prev_tail = [], None
    generated = False
    for index, seg in enumerate(segs):
        sid = seg["id"]
        prompt_file = Path(seg["prompt_file"])
        if not prompt_file.is_absolute():
            prompt_file = REPO / prompt_file
        prompt = prompt_file.read_text(encoding="utf-8").strip()
        frames_dir = work / ("%s_frames" % sid)
        out = work / ("%s.mp4" % sid)
        review_path = _review_path(work, sid)
        seed = int(seg.get("seed", 1000 + index))
        role = seg.get("role", "ref2va" if prev_tail else "fl2va")
        exists = out.is_file() and out.stat().st_size > 0
        if exists:
            print("-- %s exists, reuse --" % sid)
        else:
            kwargs = dict(recipe=seg.get("recipe") or
                          ("turbo4-mix" if route == "superres" else "film480-expand"),
                          frames_dir=str(frames_dir),
                          width=int(canvas[0]), height=int(canvas[1]),
                          refs=seg.get("refs", []))
            if prev_tail:
                kwargs["silent_video_refs"] = [str(prev_tail)]
            print("-- %s (%d frames) --" % (sid, int(seg.get("frames", 124))))
            if dry:
                cmd, env = h3render.build(prompt, int(seg.get("frames", 124)),
                                          seed, role, str(out), **kwargs)
                h3render.show(cmd, env, str(out))
            else:
                rc = h3render.run(prompt, int(seg.get("frames", 124)),
                                  seed, role, str(out), **kwargs)
                if rc:
                    raise SystemExit("segment %s failed" % sid)
            generated = True
        outputs.append(out)
        prev_tail = work / ("%s_ref.mp4" % sid)
        if dry:
            prev_tail.parent.mkdir(parents=True, exist_ok=True)
            prev_tail.touch(exist_ok=True)
            print("  tail ref ->", prev_tail, "(placeholder in dry-run)")
        elif not prev_tail.exists():
            _tail_video(frames_dir, prev_tail)

        if not batch:
            verdict = _review_verdict(review_path)
            if verdict != "pass":
                request = _write_review_request(work, sid, out, frames_dir,
                                                prev_tail, prompt)
                print("\n[ai-review] request: %s" % request)
                print("[ai-review] 看成片／尾帧／ASR，写 {\"verdict\":\"pass\"} 到 result_path。")
                if review_cmd:
                    argv = shlex.split(review_cmd) + [str(request)]
                    rc = subprocess.run(argv, cwd=REPO).returncode
                    if rc != 0:
                        print("[ai-review] command failed rc=%d; chain stopped." % rc)
                        return out
                    verdict = _review_verdict(review_path)
                if verdict != "pass":
                    print("[ai-review] %s verdict=%r; chain stopped." % (sid, verdict))
                    return out
            if generated and not review_cmd:
                print("[ai-review] %s PASS；重跑本命令自动续下一段。" % sid)
                return out

    complete = len(outputs) == len(segs) and all(p.is_file() and p.stat().st_size > 0
                                                 for p in outputs)
    if not complete:
        print("\n[ai-review] chain 尚未完成；重跑会复用已审段并继续下一段。")
        return None

    master = work / "master.mp4"
    _stitch(outputs, master, int(plan.get("stitch", {}).get("xfade", 1)), dry=dry)

    final = master
    sr = plan.get("superres")
    if route == "superres" or sr:
        size = sr.get("out_size", [canvas[0] * 4, canvas[1] * 4]) if sr else \
            [canvas[0] * 4, canvas[1] * 4]
        super = work / "super.mp4"
        _run([sys.executable, str(REPO / "tools" / "vt_superres.py"),
              "--from-mp4", str(master), "--size",
              "%dx%d" % (size[0], size[1]), "--out", str(super)], dry=dry, log=log)
        final = super

    frc = plan.get("frc")
    if frc:
        hi = work / ("final_%dfps.mp4" % int(frc["target_fps"]))
        sys.path.insert(0, str(REPO / "tools"))
        from frc import interpolate                      # noqa: E402
        if not dry:
            interpolate(final, hi, tuple(
                map(int, frc.get("size", [canvas[0], canvas[1]]))),
                fps=int(frc.get("fps", 24)),
                target_fps=int(frc["target_fps"]))
        else:
            print("  FRC ->", hi)
        final = hi

    if plan.get("qc", True):
        qc = REPO.parent / ".workbuddy" / "skills" / \
            "h3-longtake-chaining" / "scripts" / "qc_all.py"
        if qc.is_file():
            _run([sys.executable, str(qc), "--segments",
                  str(work / "segments.json"), "--master", str(final)],
                 dry=dry, log=log)
        else:
            print("  QC skipped (qc_all.py not found at %s)" % qc)

    print("\nfilm ready:", final)
    return final


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    plan_path = Path(sys.argv[1]).resolve()
    dry = "--dry-run" in sys.argv
    batch = "--batch" in sys.argv
    review_cmd = None
    if "--review-cmd" in sys.argv:
        i = sys.argv.index("--review-cmd")
        if i + 1 >= len(sys.argv):
            raise SystemExit("--review-cmd 需要命令字符串")
        review_cmd = sys.argv[i + 1]
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    execute(plan, dry=dry, batch=batch, review_cmd=review_cmd)


if __name__ == "__main__":
    main()
