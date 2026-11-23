"""Render the paired torque example and verify it against the saved trajectories."""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import SAC

from continuation_curve import digest, read_json, write_json
from mechanism_rollouts import PULSE_AT, make_study_env, run_episode
from trajectory_metrics import DT, wrapped_pitch


GROUPS = ("clean_r00", "clean_r10")
TORQUE = 320
START, END = 170, 330
PAGE, CARD, INK, MUTED = "#101823", "#172736", "#F0F4FA", "#BDD0DC"
COLORS = ("#86DCE9", "#FFC39E")


def select(report):
    a, b = (report["impulse"][g][str(TORQUE)]["episodes"] for g in GROUPS)
    for key, first in a.items():
        second = b[key]
        if (first["any_inverted_first_5_s"] and not second["any_inverted_first_5_s"]
                and second["recovery_start_after_pulse_s"] is not None
                and abs(first["pre_pulse_speed_m_s"] - second["pre_pulse_speed_m_s"]) <= .5):
            return int(key)
    raise ValueError("No discordant pulse example met the playback rule")


def replay(output, group, episode):
    prefix = output / "impulse" / f"{group}_{TORQUE}"
    receipt = read_json(prefix.with_suffix(".json"))
    model = receipt["model"]
    assert digest(prefix.with_suffix(".npz")) == receipt["trace_sha256"]
    assert digest(Path(model["path"])) == model["sha256"]
    with np.load(prefix.with_suffix(".npz")) as archive:
        position, = np.flatnonzero(archive["episode_ids"] == episode)
        expected = archive["traces"][position]
    env = make_study_env("clean", render=True)
    frames = []
    def capture(step, _row):
        if START <= step < END and step % 2 == 0:
            frames.append(Image.fromarray(env.render()).copy())
    try:
        policy = SAC.load(model["path"], device="cpu")
        actual = run_episode(policy, env, episode, torque=TORQUE, capture=capture)
    finally:
        env.close()
    np.testing.assert_array_equal(actual, expected)
    assert len(frames) == (END - START) // 2
    return frames, actual


def build(root, output, fonts):
    report = read_json(root / "mechanism_summary.json")
    episode = select(report)
    recordings = [replay(root, g, episode) for g in GROUPS]
    recovery = report["impulse"][GROUPS[1]][str(TORQUE)]["episodes"][str(episode)]["recovery_start_after_pulse_s"]
    contrasts = []
    for torque in (320, 480):
        cells = [report["impulse"][group][str(torque)] for group in GROUPS]
        counts = " → ".join(f"{cell['any_inverted_first_5_s']}/{cell['original_episodes']}" for cell in cells)
        contrasts.append(f"+{torque} N·m   Any inversion within 5 s   {counts}")

    def font(size, bold=False):
        path = fonts / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
        return ImageFont.truetype(str(path), size)

    title, subtitle, label, small, body = font(39, True), font(23), font(25, True), font(19), font(22)
    cards = ((32, "525k continuation control"), (649, "525k pitch-rate cost 0.10"))
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.with_name(output.stem + ".tmp.mp4")
    with imageio.get_writer(stage, fps=10, codec="libx264", quality=8, macro_block_size=2,
                            ffmpeg_log_level="error") as writer:
        for index, step in enumerate(range(START, END, 2)):
            canvas = Image.new("RGB", (1280, 720), PAGE)
            draw = ImageDraw.Draw(canvas)
            draw.text((31, 20), "Response to a physical torso torque pulse", fill=INK, font=title)
            draw.text((32, 74), f"Seed 0 · Episode {episode} · +320 N·m for 50 ms at 10.0 s", fill=MUTED, font=subtitle)
            time = (step + 1) * DT
            draw.text((1245, 78), f"{time:04.1f} s", fill=INK, font=label, anchor="ra")
            for i, (x, caption) in enumerate(cards):
                frames, tape = recordings[i]
                draw.rounded_rectangle((x, 118, x + 599, 549), radius=13, fill=CARD)
                draw.text((x + 16, 130), caption, fill=COLORS[i], font=label)
                pitch = float(wrapped_pitch(tape[step]))
                draw.text((x + 17, 172), f"Speed {tape[step, 0]:.2f} m/s      Pitch {pitch:+.1f}°",
                          fill=INK, font=body)
                visual = frames[index]
                w, h = visual.size
                crop_height = round(w * 309 / 565)
                bottom = round(h * .965)
                crop = visual.crop((0, bottom - crop_height, w, bottom)).resize((565, 309), Image.Resampling.LANCZOS)
                canvas.paste(crop, (x + 17, 211))
                if abs(pitch) > 90:
                    draw.text((x + 22, 524), "INVERTED", fill="#FFC39E", font=small)
            if PULSE_AT <= step <= PULSE_AT + 12:
                draw.rounded_rectangle((33, 568, 1248, 601), radius=7, fill="#49372E")
                draw.text((52, 571), "TORQUE PULSE AT 10.0 s", fill="#FFD2B8", font=body)
            elif step >= PULSE_AT + 40:
                draw.text((35, 568), f"Paired example · Pitch-rate arm recovers upright running at {recovery:.2f} s",
                          fill="#A7E3E5", font=body)
            for y, text in zip((626, 658), contrasts, strict=True):
                draw.text((35, y), text, font=body, fill=INK)
            writer.append_data(np.asarray(canvas))
    stage.replace(output)
    write_json(output.with_suffix(".json"), {"episode": episode, "torque_nm": TORQUE, "groups": GROUPS,
                                             "replay_verified": True, "video_sha256": digest(output)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("study", "output", "fonts"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    build(args.study, args.output, args.fonts)
