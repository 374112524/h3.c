#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One-command long-take pipeline: segments -> tail refs -> stitch -> superres -> FRC -> QC.

The pieces already exist; this module only wires them in the order the
long-take workflow needs. Nothing here reimplements a generator or a scaler.

    python3 tools/film.py plan.yaml --dry-run
    python3 tools/film.py plan.yaml

Plan format (JSON or minimal YAML via json-compatible syntax):
{
  "name": "my-film",
  "canvas": [1344, 768],          # delivery canvas (WxH)
  "route": "twopass" | "superres",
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


def execute(plan, dry=False):
    work = WORK / plan.get("name", "film")
    work.mkdir(parents=True, exist_ok=True)
    canvas = plan.get("canvas", [1344, 768])
    route = plan.get("route", "twopass")
    segs = plan.get("segments", [])
    if not segs:
        raise SystemExit("plan has no segments")
    log = work / "pipeline.log"

    print("== film: %d segments, route=%s, canvas=%s ==" %
          (len(segs), route, "x".join(map(str, canvas))))
    outputs, prev_tail = [], None
    for index, seg in enumerate(segs):
        sid = seg["id"]
        prompt_file = Path(seg["prompt_file"])
        if not prompt_file.is_absolute():
            prompt_file = REPO / prompt_file
        prompt = prompt_file.read_text(encoding="utf-8").strip()
        frames_dir = work / ("%s_frames" % sid)
        out = work / ("%s.mp4" % sid)
        seed = int(seg.get("seed", 1000 + index))
        role = seg.get("role", "ref2va" if prev_tail else "fl2va")
        kwargs = dict(recipe=seg.get("recipe") or
                      ("turbo4-mix" if route == "superres" else "film480-mix"),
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
            rc = 0
        else:
            rc = h3render.run(prompt, int(seg.get("frames", 124)),
                              seed, role, str(out), **kwargs)
        if rc:
            raise SystemExit("segment %s failed" % sid)
        outputs.append(out)
        prev_tail = work / ("%s_ref.mp4" % sid)
        if dry:
            # h3render.build validates ref paths even in preview; touch a
            # placeholder so the downstream command can be shown in full.
            prev_tail.parent.mkdir(parents=True, exist_ok=True)
            prev_tail.touch(exist_ok=True)
            print("  tail ref ->", prev_tail, "(placeholder in dry-run)")
        else:
            _tail_video(frames_dir, prev_tail)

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
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    execute(plan, dry=dry)


if __name__ == "__main__":
    main()
