"""Build the course demo from the verified Track 3 replays and trajectories."""

import argparse
import json
from pathlib import Path
from statistics import mean
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "track3_evidence/data"
CONFIRMATION = ROOT / "track3_torso_stability/results/confirmation_525k_summary.json"
OPENING = ("baseline_vs_smooth_0p1_seed1_ep500010.mp4", 39, 11)
COVERAGE = (
    ("evidence/matrix.mp4", 8, 9),
    ("evidence/actor.mp4", 11, 7),
    ("evidence/noise.mp4", 13, 7),
    ("evidence/fresh.mp4", 25.5, 4),
    ("evidence/fresh.mp4", 46, 4),
)
ENCODE = ("-an", "-c:v", "libx264", "-threads", "4", "-crf", "20", "-preset", "fast", "-g", "20")
FONT_DIR = Path(get_data_path()) / "fonts/ttf"
BG, CARD, TEXT, MUTED = "#101823", "#172736", "#F0F4FA", "#BDD0DC"
COLORS = ("#86DCE9", "#FFB48C")


def ffmpeg_command(*args):
    return ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *map(str, args)]


def font(size, bold=False):
    family = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(FONT_DIR / family), size)


def cut(videos, segment, spec, badge=None):
    filename, start, duration = spec
    filters = "scale=1600:900:flags=lanczos,setsar=1,fps=20"
    badge_input = ()
    if badge is None:
        filter_args = ("-vf", filters + ",format=yuv420p")
    else:
        badge_input = ("-i", badge)
        filter_args = ("-filter_complex", f"[0:v]{filters}[cut];[cut][1:v]overlay=0:0,format=yuv420p")
    subprocess.run(ffmpeg_command(
        "-ss", start, "-i", videos / filename, *badge_input, "-t", duration, *filter_args,
        *ENCODE, segment,
    ), check=True)


def opening_badge(output):
    layer = Image.new("RGBA", (1600, 900))
    draw = ImageDraw.Draw(layer)
    draw.rounded_rectangle((994, 17, 1569, 58), radius=9, fill="#332B2C", outline="#6B4C44", width=2)
    draw.text((1281, 37), "λ = 0.1 comparison  ·  Original episode 39–50 s",
              font=font(21, True), fill="#FFC39E", anchor="mm")
    layer.save(output)


def matched_samples():
    receipt = json.loads((DATA / "torso-receipt.json").read_text())
    assert receipt["training_seed"] == 2 and receipt["episode"] == 503025
    assert [p["label"] for p in receipt["panels"][:2]] == ["525k continuation control", "Pitch-rate cost"]
    with np.load(DATA / "torso-trace.npz") as raw:
        trace = raw["traces"][:2]
    speed = np.stack([
        np.convolve(np.pad(row, (9, 0), mode="edge"), np.full(10, .1), mode="valid")
        for row in trace[:, :, 0]
    ])
    pitch = trace[:, :, 1]
    gap = np.abs(speed[0] - speed[1])
    matched = (gap <= .50) & np.all((speed >= 1) & (np.abs(pitch) <= 45), axis=0)
    matched[:100] = False
    # A 10 Hz replay frame represents two saved 20 Hz simulator steps.
    replay_frames = matched.reshape(-1, 2).all(axis=1)
    starts = np.flatnonzero(replay_frames & ~np.r_[False, replay_frames[:-1]])
    ends = np.flatnonzero(replay_frames & ~np.r_[replay_frames[1:], False]) + 1
    windows = sorted(sorted(zip(starts, ends, strict=True), key=lambda p: p[1] - p[0], reverse=True)[:4])
    assert len(windows) == 4
    return speed, pitch, gap, windows


def confirmation_text():
    report = json.loads(CONFIRMATION.read_text())
    seed_rows = [row["pitch_rate_only_vs_control"] for row in report["matched_speed"]["clean"]]
    p90 = [mean(row[arm]["pitch_abs_p90_deg"] for row in seed_rows) for arm in ("reference", "candidate")]
    rate = [mean(row[arm]["pitch_abs_change_deg_s"] for row in seed_rows) for arm in ("reference", "candidate")]
    kept = report["confirmation_checks"]["clean_retention_vs_control"]
    return (
        f"Pitch P90  {p90[0]:.2f}° → {p90[1]:.2f}°",
        f"Pitch-change rate  {(rate[1] / rate[0] - 1):+.1%}",
        f"Retained  {kept['return']:.1%} return  ·  {kept['mean_x_velocity']:.1%} speed",
    )


def matched_canvas(speed, pitch, windows):
    base = Image.new("RGB", (1600, 900), BG)
    d = ImageDraw.Draw(base)
    d.text((32, 18), "Torso pitch at matched running speeds", fill=TEXT, font=font(42, True))
    d.text((32, 79), "Seed 2  /  Episode 503025  /  Same 500k parent and +25k training steps",
           fill=MUTED, font=font(23))
    d.text((32, 120), "Excerpts with a speed gap ≤ 0.50 m/s  ·  Speed uses a 0.5 s rolling mean",
           fill="#D2E3EC", font=font(22))

    steps = np.concatenate([np.arange(a * 2, b * 2) for a, b in windows])
    averages = speed[:, steps].mean(axis=1)
    rates = (np.diff(pitch, axis=1) + 180) % 360 - 180
    shown_rates = np.concatenate([rates[:, a*2:b*2-1] for a, b in windows], axis=1)
    shown_rates = np.abs(shown_rates).mean(axis=1) * 20
    for i, (x, title) in enumerate(zip((32, 810), ("525k continuation control", "525k pitch-rate cost only"), strict=True)):
        d.rounded_rectangle((x, 167, x + 758, 681), radius=14, fill=CARD, outline="#2B4153", width=2)
        d.text((x + 22, 183), title, fill=COLORS[i], font=font(30, True))
        d.text((x + 22, 238), "LIVE SPEED", fill=MUTED, font=font(17, True))
        d.text((x + 410, 238), "SIGNED TORSO PITCH", fill=MUTED, font=font(17, True))
        d.text((x + 22, 637),
               f"Excerpt means  {averages[i]:.2f} m/s  ·  {shown_rates[i]:.1f}°/s absolute pitch change",
               fill=MUTED, font=font(19))

    d.rounded_rectangle((32, 710, 1568, 861), radius=13, fill="#202F3E")
    d.text((54, 728), "FRESH EVALUATION  /  THREE TRAINING SEEDS  /  180 PAIRED CLEAN EPISODES",
           fill=MUTED, font=font(22, True))
    for x, stat in zip((54, 493, 919), confirmation_text(), strict=True):
        d.text((x, 784), stat, fill=TEXT, font=font(27, True))
    return base


def matched_cut(videos, target):
    speed, pitch, gap, windows = matched_samples()
    base = matched_canvas(speed, pitch, windows)
    stamp, live = font(21), font(36, True)
    selection = "+".join(f"between(n,{a},{b - 1})" for a, b in windows)
    # Crop the existing render to its two verified side-by-side views before piping pixels.
    width, height = 1248, 215
    source = videos / "evidence/torso.mp4"
    filter_graph = f"select='{selection}',format=rgb24,crop={width}:{height}:170:171"
    decode = ffmpeg_command(
        "-i", source, "-vf", filter_graph, "-an", "-fps_mode", "passthrough",
        "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    )
    encode = ffmpeg_command(
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1600x900", "-r", "10", "-i", "pipe:0",
        "-vf", "setsar=1,fps=20,format=yuv420p", *ENCODE, target,
    )
    with subprocess.Popen(decode, stdout=subprocess.PIPE) as reader, subprocess.Popen(
        encode, stdin=subprocess.PIPE
    ) as writer:
        for start, end in windows:
            for index in range(start, end):
                raw = reader.stdout.read(width * height * 3)
                if len(raw) != width * height * 3:
                    raise RuntimeError("Torso replay ended before all matched frames were decoded.")
                views = Image.frombytes("RGB", (width, height), raw)
                frame = base.copy()
                d = ImageDraw.Draw(frame)
                step = index * 2 + 1
                d.text((1568, 82), f"Episode clock {(step + 1) / 20:.1f} s", anchor="ra", fill=TEXT, font=stamp)
                d.text((1568, 122), f"Speed gap {gap[step]:.2f} m/s", anchor="ra", fill=TEXT, font=stamp)
                for i, x in enumerate((32, 810)):
                    d.text((x + 22, 265), f"{speed[i,step]:.2f} m/s", fill=TEXT, font=live)
                    d.text((x + 410, 265), f"{pitch[i,step]:+.1f}°", fill=COLORS[i], font=live)
                    left = i * 768
                    view = views.crop((left, 0, left + 480, height)).resize((688, 308), Image.Resampling.LANCZOS)
                    frame.paste(view, (x + 35, 317))
                writer.stdin.write(frame.tobytes())
        assert reader.stdout.read(1) == b""
        writer.stdin.close()
        if reader.wait() or writer.wait():
            raise RuntimeError("FFmpeg could not render the matched-speed comparison.")
    print("Matched episode windows (seconds):", [(a / 10, b / 10) for a, b in windows])


def primary_parent_cut():
    """Select the seven seconds with the smallest RMS gap in rolling speed."""
    with np.load(DATA / "primary-parent-trace.npz") as recorded:
        speed = recorded["traces"][:2, :, 0]
    rolling = np.stack([
        np.convolve(np.pad(row, (9, 0), mode="edge"), np.full(10, .1), mode="valid")
        for row in speed
    ])
    # Exclude the first five seconds and start only on a rendered 10 Hz frame.
    windows = np.lib.stride_tricks.sliding_window_view(np.square(rolling[0] - rolling[1]), 140)[100::2]
    error = windows.mean(axis=1)
    start = int(error.argmin())
    print(f"Course-parent excerpt starts at {5 + start / 10:.1f} s with RMS speed gap {np.sqrt(error[start]):.3f} m/s")
    return "evidence/primary-parent.mp4", 5 + start / 10, 7


def build(videos, target):
    with TemporaryDirectory(prefix="track3-demo-") as temp:
        directory = Path(temp)
        coverage = (*COVERAGE[:2], primary_parent_cut(), *COVERAGE[2:])
        segments = [directory / f"cut-{i}.mp4" for i in range(2 + len(coverage))]
        badge = directory / "opening-badge.png"
        opening_badge(badge)
        cut(videos, segments[0], OPENING, badge)
        matched_cut(videos, segments[1])
        for segment, spec in zip(segments[2:], coverage, strict=True):
            cut(videos, segment, spec)
        manifest = directory / "cuts.txt"
        manifest.write_text("".join(f"file {segment.name}\n" for segment in segments))
        subprocess.run(ffmpeg_command(
            "-f", "concat", "-safe", "1", "-i", manifest, "-c", "copy", "-movflags", "+faststart",
            "-metadata", "title=Torso Stability in HalfCheetah", target,
        ), check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    build(args.videos, args.target)
