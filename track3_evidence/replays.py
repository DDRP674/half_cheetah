"""Collect Track 3 evidence and render deterministic matched policy replays."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

ROOT_SETTINGS = {
    "matrix": ("500k reward and training variants", "In this clean episode, compare the running styles across all nine configurations.", 0, 500010, 0.0, 3),
    "noise": ("A matched success and failure under observation noise", "The baseline stays inverted through much of this rollout. The action-penalty policy stays upright.", 0, 500029, 0.05, 2),
    "actor": ("100k actor-loss pilots", "Both temporal loss weights are shown on the same episode as the baseline and fixed reward-penalty checkpoint.", 2, 502010, 0.0, 2),
    "torso": ("525k torso reward ablation", "All four policies continued from the same 500k parent checkpoint for this training seed.", 2, 503025, 0.0, 2),
    "fresh": ("Fresh noise evaluation", "Illustrative paired case. The report gives the inversion counts over all 180 episodes per policy.", 2, None, 0.05, 3),
    "primary-parent": ("525k torso ablation from the course policy", "The four arms continue the same 500k action-cost policy. Evaluation uses the original reward.", 0, 518000, 0.0, 2),
}
METHODS = {
    "baseline": "SAC baseline",
    "smooth_0p03": "Action cost 0.03",
    "smooth_0p1": "Action cost 0.1",
    "smooth_0p3": "Action cost 0.3",
    "upright_0p5_smooth_0": "Upright 0.5",
    "upright_0p5_smooth_0p3": "Upright + action cost",
    "coord_0p1_smooth_0": "Coordination 0.1",
    "coord_0p1_smooth_0p3": "Coordination + action cost",
    "obs_noise_0p05": "Observation noise training",
}
CONDITIONS = ("clean", "reset_02", "obs_005", "obs_010")


def load_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def run_path(reference, group, seed):
    return reference / "results" / group / f"seed_{seed}" / f"main-rerun-seed-{seed}"


def csv_episode(path, seed, digest=None):
    row, = (row for row in load_csv(path) if int(row["episode_seed"]) == seed)
    return dict(row, model_sha256=digest or row["model_sha256"])


def json_episode(path, seed):
    case = json.loads(path.read_text())
    row, = (row for row in case["episodes"] if row["episode_seed"] == seed)
    return dict(row, model_sha256=case["model_sha256"])


def collection(args):
    args.output.mkdir(parents=True, exist_ok=True)
    base = args.reference / "analysis" / "unified_final_noise_20261119"
    curves, endpoints = {}, {}
    for group in METHODS:
        curves[group], endpoints[group] = [], {}
        for seed in range(3):
            periodic = load_csv(run_path(args.reference, group, seed) / "evaluations/checkpoints.csv")
            points = [(int(r["checkpoint_step"]), float(r["mean_return"]), float(r["wall_time_seconds"]))
                      for r in periodic if r["condition"] == "default"]
            points = [v for v in points if v[0] in range(50000, 500001, 50000)]
            assert [x[0] for x in points] == list(range(50000, 500001, 50000)), (group, seed, points)
            curves[group].append(points)
        for condition in CONDITIONS:
            endpoints[group][condition] = []
            for seed in range(3):
                rows = load_csv(base / f"{group}-seed{seed}_{condition}_episodes.csv")
                assert [int(x["episode_seed"]) for x in rows] == list(range(500000, 500030))
                fields = ("return", "forward_reward", "control_cost", "mean_x_velocity",
                          "mean_action_change_l2", "mean_abs_torso_pitch")
                endpoints[group][condition].append({
                    **{key: mean(float(row[key]) for row in rows) for key in fields},
                    "inversions": sum(float(r["upside_down_fraction"]) > .1 for r in rows),
                })
    (args.output / "matrix.json").write_text(json.dumps({"curves": curves, "endpoints": endpoints}, indent=2) + "\n")

    def panel(name, model, record):
        return {"label": name, "model": str(model), "record": record}

    def main_panel(group, seed, ep, condition):
        prefix = f"{group}-seed{seed}_{condition}"
        receipt = json.loads((base / f"{prefix}_receipt.json").read_text())
        return panel(METHODS[group], run_path(args.reference, group, seed) / "models/final_model.zip",
                     csv_episode(base / f"{prefix}_episodes.csv", ep, receipt["model_sha256"]))

    def actor_panel(group, label, reference, seed, ep):
        if group == "temporal_actor":
            run = reference / "results" / group / f"seed_{seed}" / "pilot-100k"
        else:
            run = run_path(args.reference, group, seed)
        return panel(label, run / "checkpoints/sac_step_000100000.zip",
                     csv_episode(reference / "evaluation" / f"{group}-seed{seed}-clean.csv", ep))

    def torso_panel(group, label, seed, ep, folder, condition):
        if group == "parent":
            model = run_path(args.reference, "upright_0p5_smooth_0p3", seed) / "models/final_model.zip"
        else:
            model = args.ablation / "training" / group / f"seed_{seed}" / "final_model.zip"
        return panel(label, model, json_episode(folder / f"{group}-seed{seed}-{condition}.json", ep))

    scenes = {}
    for key, (title, description, seed, episode, noise, cols) in ROOT_SETTINGS.items():
        if key == "primary-parent" and args.primary_parent is None:
            continue
        condition = "obs_005" if noise else "clean"
        if key in ("matrix", "noise"):
            groups = METHODS if key == "matrix" else ("baseline", "smooth_0p3")
            panels = [main_panel(g, seed, episode, condition) for g in groups]
        elif key == "actor":
            panels = [actor_panel(g, label, root, seed, episode) for g, label, root in (
                ("baseline", "100k SAC baseline", args.actor_w10),
                ("smooth_0p3", "100k action cost 0.3", args.actor_w10),
                ("temporal_actor", "Actor loss weight 10", args.actor_w10),
                ("temporal_actor", "Actor loss weight 1", args.actor_w1),
            )]
        elif key == "torso":
            panels = [torso_panel(g, label, seed, episode, args.ablation / "evaluation", condition) for g, label in (
                ("control", "525k continuation control"), ("pitch_rate_only", "Pitch-rate cost"),
                ("inversion_only", "Extra inversion cost"), ("torso_cost", "Both torso costs"),
            )]
        elif key == "primary-parent":
            panels = [
                panel(label, args.primary_parent / "training" / group / f"seed_{seed}" / "final_model.zip",
                      json_episode(args.primary_parent / "evaluation" / f"{group}-seed{seed}-{condition}.json", episode))
                for group, label in (("control", "525k continuation control"), ("pitch_rate_only", "Pitch-rate cost"),
                                     ("inversion_only", "Extra inversion cost"), ("torso_cost", "Both torso costs"))
            ]
        else:
            evaluation = args.fresh / "evaluation"
            named = (("parent", "500k parent"), ("control", "525k continuation control"), ("pitch_rate_only", "525k pitch-rate cost"))
            rows = [json.loads((evaluation / f"{g}-seed{seed}-{condition}.json").read_text())["episodes"] for g, _ in named]
            cases = sorted([c for p, c, r in zip(*rows, strict=True)
                            if c["upside_down_fraction"] > .1 and max(p["upside_down_fraction"], r["upside_down_fraction"]) <= .1],
                           key=lambda r: r["return"])
            assert cases
            episode = cases[len(cases) // 2]["episode_seed"]
            panels = [torso_panel(g, label, seed, episode, evaluation, condition) for g, label in named]
        scenes[key] = dict(title=title, description=description, training_seed=seed, episode=episode,
                           noise=noise, columns=cols, panels=panels)
    (args.output / "replay_inputs.json").write_text(json.dumps(scenes, indent=2) + "\n")


def render(output, scene):
    import math
    import gymnasium as gym
    import imageio.v2 as imageio
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from OpenGL.GL import GL_RENDERER, glGetString
    from stable_baselines3 import SAC
    from baseline.baseline_core import GaussianObservationNoise

    spec = json.loads((output / "replay_inputs.json").read_text())[scene]
    ep, noise = spec["episode"], spec["noise"]
    width, height = 1600, 900
    bg, card, fg, muted = "#101823", "#172736", "#F0F4FA", "#B7CAD8"

    def font(size, bold=False):
        family = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/" + family, size)

    fonts = [font(38, True), font(23), font(25, True), font(21), font(20)]
    columns = spec["columns"]
    rows = math.ceil(len(spec["panels"]) / columns)
    cell_w, cell_h = (width - 64) // columns, 695 // rows
    base = Image.new("RGB", (width, height), bg)
    canvas = ImageDraw.Draw(base)
    canvas.text((32, 16), spec["title"], fg, font=fonts[0])
    canvas.text((32, 67), f"Training seed {spec['training_seed']}  |  Episode {ep}  |  "
                            + (f"Observation noise SD {noise}" if noise else "Clean observations"), muted, font=fonts[1])
    canvas.text((32, 813), spec["description"], fg, font=fonts[4])
    canvas.text((32, 850), "Speed and pitch are instantaneous. Return and inverted time are full-episode totals.", muted, font=fonts[4])
    runs = []
    for i, panel in enumerate(spec["panels"]):
        model = Path(panel["model"])
        record = panel["record"]
        digest = hashlib.sha256(model.read_bytes()).hexdigest()
        assert digest == record["model_sha256"], model
        policy = SAC.load(model, device="cpu")
        assert policy.num_timesteps == int(record["checkpoint_step"])
        env = gym.make("HalfCheetah-v5", reset_noise_scale=.1, render_mode="rgb_array",
                       camera_name="track", width=480, height=300)
        if noise:
            env = GaussianObservationNoise(env, noise)
        env.action_space.seed(ep)
        env.unwrapped.model.geom("floor").size[0] = 650.0
        obs, _ = env.reset(seed=ep)
        x, y = 32 + i % columns * cell_w, 104 + i // columns * cell_h
        canvas.rounded_rectangle((x, y, x + cell_w - 12, y + cell_h - 10), radius=10, fill=card)
        canvas.text((x + 15, y + 7), panel["label"], fg, font=fonts[2])
        canvas.text((x + 15, y + cell_h - 39), f"Return {float(record['return']):,.0f}     "
                    f"Inverted {float(record['upside_down_fraction']):.1%}", muted, font=fonts[4])
        runs.append(dict(policy=policy, env=env, obs=obs, trace=[], x=x, y=y))
    stage = output / f"{scene}.tmp.mp4"
    try:
        with imageio.get_writer(stage, fps=10, codec="libx264", quality=7,
                                macro_block_size=1, pixelformat="yuv420p", ffmpeg_log_level="error",
                                output_params=["-threads", "2", "-movflags", "+faststart"]) as writer:
            for step in range(1000):
                for run in runs:
                    env = run["env"]
                    action, _ = run["policy"].predict(run["obs"], deterministic=True)
                    run["obs"], reward, terminated, truncated, info = env.step(action)
                    pitch = (env.unwrapped.data.qpos[2] + np.pi) % (2 * np.pi) - np.pi
                    run["trace"].append([info["x_velocity"], np.rad2deg(pitch), reward,
                                         info["reward_forward"], -info["reward_ctrl"]])
                    assert not terminated and truncated == (step == 999)
                if step % 2 == 1:
                    frame = base.copy()
                    draw = ImageDraw.Draw(frame)
                    draw.text((width - 32, 68), f"{(step+1)/20:05.1f} s", fg, font=fonts[1], anchor="ra")
                    for run in runs:
                        x, y = run["x"], run["y"]
                        speed, pitch, *_ = run["trace"][-1]
                        color = "#FFC094" if abs(pitch) > 90 else "#9DDFEC"
                        draw.text((x + 15, y + 37), f"{speed:5.2f} m/s    {pitch:+6.1f}°"
                                  + ("  inverted" if abs(pitch) > 90 else ""), color, font=fonts[3])
                        view = Image.fromarray(run["env"].render()).crop((0, 65, 480, 280))
                        view.thumbnail((cell_w - 30, cell_h - 111), Image.Resampling.LANCZOS)
                        frame.paste(view, (x + (cell_w - 12 - view.width) // 2, y + 67))
                    if step == 1:
                        renderer = glGetString(GL_RENDERER).decode()
                        assert "llvmpipe" in renderer, renderer
                        print(f"{scene}: {renderer}", flush=True)
                    writer.append_data(np.asarray(frame))
                if (step + 1) % 250 == 0:
                    print(f"{scene}: simulated {step+1}/1000 steps", flush=True)
        traces = np.asarray([run["trace"] for run in runs])
        checks = []
        for i, panel in enumerate(spec["panels"]):
            record = panel["record"]
            trace = traces[i]
            reproduced = (float(trace[:, 2].sum()), float(trace[:, 3].sum()), float(trace[:, 4].sum()),
                          float((np.abs(trace[:, 1]) > 90).mean()))
            recorded = [float(record[k]) for k in ("return", "forward_reward", "control_cost", "upside_down_fraction")]
            np.testing.assert_allclose(reproduced, recorded, atol=1e-8, rtol=0)
            checks.append({"label": panel["label"], "model_sha256": record["model_sha256"], "return": reproduced[0],
                           "forward_reward": reproduced[1], "control_cost": reproduced[2], "inverted_fraction": reproduced[3]})
        (output / f"{scene}-receipt.json").write_text(json.dumps({
            "training_seed": spec["training_seed"], "episode": ep, "noise": noise, "panels": checks,
        }, indent=2) + "\n")
        np.savez_compressed(output / f"{scene}-trace.npz", traces=traces)
        stage.replace(output / f"{scene}.mp4")
    finally:
        stage.unlink(missing_ok=True)
        for run in runs:
            run["env"].close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scene", choices=ROOT_SETTINGS)
    for name in ("reference", "actor-w10", "actor-w1", "ablation", "fresh", "primary-parent"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if args.scene is None:
        if any(getattr(args, name) is None for name in ("reference", "actor_w10", "actor_w1", "ablation", "fresh")):
            parser.error("Collection requires --reference, --actor-w10, --actor-w1, --ablation, and --fresh.")
        collection(args)
    else:
        render(args.output, args.scene)
