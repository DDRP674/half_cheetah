"""Put full-episode pitch traces and inversion landmarks below the noisy replays."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def overlay(data, scene, target, font_dir):
    entries = json.loads((data / f"{scene}-receipt.json").read_text())["panels"]
    with np.load(data / f"{scene}-trace.npz") as raw:
        rows = raw["traces"]
    canvas = Image.new("RGBA", (1600, 900))
    draw = ImageDraw.Draw(canvas)
    small = ImageFont.truetype(str(font_dir / "DejaVuSans.ttf"), 16)
    heading = ImageFont.truetype(str(font_dir / "DejaVuSans-Bold.ttf"), 21)
    for i, row in enumerate(rows):
        x = 32 + i * (1536 // len(entries))
        w = 1536 // len(entries) - 48
        y, h = 477, 196
        draw.text((x + 15, 414), "Signed torso pitch over all 50 s", font=heading, fill="#F0F4FA")
        pitch = row[:, 1]
        bx = x + 54
        span = w - 35
        for degree in (-180, -90, 0, 90, 180):
            yy = y + h * (180 - degree) / 360
            draw.line((bx, yy, bx + span, yy), fill="#425A70", width=1)
            draw.text((bx - 9, yy), str(degree) + "°", font=small, fill="#B7CAD8", anchor="rm")
        for t in (0, 10, 20, 30, 40, 50):
            xx = bx + t / 50 * span
            draw.text((xx, y+h+10), str(t), font=small, fill="#B7CAD8", anchor="mt")
        pts = [(bx + (k+1)/1000*span, y + h*(180-a)/360) for k, a in enumerate(pitch)]
        draw.line(pts, fill="#9DDFEC", width=2)
        sustained = np.flatnonzero(np.convolve((np.abs(pitch) > 90).astype(int), np.ones(20, int), "valid") == 20)
        if len(sustained):
            t = (int(sustained[0]) + 1)/20
            qx = bx + t/50*span
            draw.line((qx, y, qx, y+h), fill="#FFC094", width=3)
            note = f"First sustained inversion at {t:.2f} s"
            color = "#FFC094"
        else:
            note = "No sustained inversion"
            color = "#B8E9CF"
        draw.text((x + 15, 717), note, fill=color, font=heading)
    canvas.save(target)


def build(data, source, target, scene, font_dir):
    with TemporaryDirectory(prefix="track3-noise-overlay-") as work:
        layer = Path(work) / "overlay.png"
        overlay(data, scene, layer, font_dir)
        subprocess.run([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source), "-i", str(layer),
            "-filter_complex", "overlay=0:0", "-an", "-c:v", "libx264", "-threads", "4",
            "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target),
        ], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("scene", choices=("noise", "fresh"))
    parser.add_argument("font_dir", type=Path)
    args = parser.parse_args()
    build(args.data, args.source, args.target, args.scene, args.font_dir)
