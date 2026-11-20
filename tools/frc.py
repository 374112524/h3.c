#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FRC / frame interpolation wrapper for tools/vtfrc and tools/vtlfi.

Two modes:
  * raw pipe: feed an mp4 through ffmpeg -> vtfrc --raw -> ffmpeg to a new mp4
    (no intermediate PNGs, exact frame control).
  * PNG sequence: decode frames to a temp dir, run vtfrc/vtlfi, re-encode.

Example:
    from frc import interpolate
    interpolate("in.mp4", "out_120.mp4", size=(1440, 2560), fps=24, target_fps=120)
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
VTFRC = REPO / "tools" / "vtfrc"
VTLFI = REPO / "tools" / "vtlfi"
FFMPEG = os.environ.get("H3_FFMPEG", "/opt/homebrew/bin/ffmpeg")


def _run(argv, **kw):
    print("  " + " ".join(str(a) for a in argv), flush=True)
    return subprocess.run([str(a) for a in argv], check=True, **kw)


def interpolate(src, dst, size, fps=24, target_fps=120, quality="quality",
                method="vtfrc"):
    """Raise the frame rate of `src` and write `dst`.

    size: (width, height) of the input frames.
    method: "vtfrc" (macOS 15.4+, arbitrary phases) or "vtlfi" (macOS 26+).
    Returns the output path.
    """
    src, dst = Path(src), Path(dst)
    if not src.is_file():
        raise SystemExit("input not found: %s" % src)
    if target_fps <= fps:
        raise SystemExit("target_fps must be greater than fps")
    factor = target_fps / float(fps)
    if not VTFRC.is_file() and method == "vtfrc":
        raise SystemExit("vtfrc missing: run `make tools` in %s" % REPO)
    if not VTLFI.is_file() and method == "vtlfi":
        raise SystemExit("vtlfi missing: run `make tools` in %s" % REPO)

    w, h = size
    if method == "vtfrc":
        # phases for 2x..5x: evenly spaced sub-frame positions
        phases = [round(i / factor, 4) for i in range(1, int(round(factor)))]
        cmd = [VTFRC, "--raw", "--size", "%dx%d" % (w, h),
               "--frames", "0", "--fps", str(fps), "--q", quality]
        cmd += ["--phases", ",".join(str(p) for p in phases)]
        # vtfrc's raw mode reads a fixed frame count; probe from the source.
        count = _frame_count(src)
        cmd[cmd.index("--frames") + 1] = str(count)
        print("FRC %s: %d frames, %d phases -> %s" %
              (src.name, count, len(phases), dst.name), flush=True)
        # ffmpeg rgba -> vtfrc -> ffmpeg rgba, all via pipes
        dec = subprocess.Popen(
            [FFMPEG, "-v", "error", "-i", str(src), "-f", "rawvideo",
             "-pix_fmt", "rgba", "-"], stdout=subprocess.PIPE)
        scaler = subprocess.Popen(
            [str(a) for a in cmd], stdin=dec.stdout, stdout=subprocess.PIPE)
        dec.stdout.close()
        enc = subprocess.Popen(
            [FFMPEG, "-y", "-v", "error",
             "-f", "rawvideo", "-pix_fmt", "rgba",
             "-s", "%dx%d" % (w, h), "-r", str(target_fps), "-i", "-",
             "-c:v", "libx264", "-crf", "17", "-preset", "slow",
             "-pix_fmt", "yuv420p", "-an", str(dst)], stdin=scaler.stdout)
        scaler.stdout.close()
        rc = enc.wait()
        if dec.wait() or scaler.wait() or rc:
            raise SystemExit("FRC pipeline failed")
    else:
        raise SystemExit("vtlfi PNG mode not wired into the raw pipeline yet; "
                         "use method='vtfrc'")
    return dst


def _frame_count(path):
    out = subprocess.run(
        [FFMPEG, "-v", "error", "-select_streams", "v:0",
         "-count_frames", "-show_entries", "stream=nb_read_frames",
         "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True)
    return int(out.stdout.strip().splitlines()[0])


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--size", required=True, help="WxH of the input frames")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--target-fps", type=int, default=120)
    ap.add_argument("--quality", default="quality")
    ap.add_argument("--method", choices=("vtfrc", "vtlfi"), default="vtfrc")
    a = ap.parse_args()
    w, h = (int(v) for v in a.size.lower().split("x"))
    interpolate(a.src, a.dst, (w, h), a.fps, a.target_fps,
                a.quality, a.method)
    print("wrote", a.dst)


if __name__ == "__main__":
    main()
