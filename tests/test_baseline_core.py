import json
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

from baseline.baseline_core import (
    ActionSmoothnessRewardWrapper,
    PeriodicCoordinationTracker,
    capture_manifest,
    create_run_paths,
    evaluate_policy_episodes,
    evaluation_seeds,
    make_env,
)


def _coordination_result(joint_velocities, *, window_size=64):
    tracker = PeriodicCoordinationTracker(
        window_size=window_size,
        segment_size=32,
        dt=0.05,
    )
    result = None
    for values in joint_velocities:
        result = tracker.update(values, x_velocity=8.0)
    return tracker, result


def test_periodic_coordination_tracker_rewards_shared_frequency_and_stable_phase():
    time = np.arange(64) * 0.05
    back = np.column_stack(
        [np.sin(2 * np.pi * 2.5 * time + phase) for phase in (0.0, 0.3, 0.6)]
    )
    front = np.column_stack(
        [
            np.sin(2 * np.pi * 2.5 * time + phase + np.pi)
            for phase in (0.0, 0.3, 0.6)
        ]
    )

    _, result = _coordination_result(np.column_stack((back, front)))

    assert result["coordination_frequency_score"] > 0.7
    assert result["coordination_phase_score"] > 0.9
    assert result["coordination_score"] > 0.5


def test_periodic_coordination_tracker_rejects_mismatched_limb_frequencies():
    time = np.arange(64) * 0.05
    back = np.column_stack(
        [np.sin(2 * np.pi * 2.5 * time + phase) for phase in (0.0, 0.3, 0.6)]
    )
    front = np.column_stack(
        [np.sin(2 * np.pi * 3.75 * time + phase) for phase in (0.0, 0.3, 0.6)]
    )

    _, result = _coordination_result(np.column_stack((back, front)))

    assert result["coordination_frequency_score"] < 0.2
    assert result["coordination_score"] < 0.2


def test_periodic_coordination_tracker_rejects_phase_drift():
    time = np.arange(64) * 0.05
    phase_drift = np.repeat([0.0, np.pi / 2, np.pi, 3 * np.pi / 2], 16)
    back = np.column_stack(
        [np.sin(2 * np.pi * 2.5 * time + phase) for phase in (0.0, 0.3, 0.6)]
    )
    front = np.column_stack(
        [
            np.sin(2 * np.pi * 2.5 * time + phase + phase_drift)
            for phase in (0.0, 0.3, 0.6)
        ]
    )

    _, result = _coordination_result(np.column_stack((back, front)))

    assert result["coordination_phase_score"] < 0.5


def test_periodic_coordination_tracker_zeroes_static_warmup_and_reset():
    tracker = PeriodicCoordinationTracker(window_size=64, segment_size=32, dt=0.05)
    warmup = tracker.update(np.zeros(6), x_velocity=8.0)
    for _ in range(63):
        static = tracker.update(np.zeros(6), x_velocity=8.0)

    assert warmup["coordination_score"] == 0.0
    assert static["coordination_score"] == 0.0
    assert static["coordination_motion_gate"] == 0.0

    tracker.reset()
    after_reset = tracker.update(np.ones(6), x_velocity=8.0)
    assert after_reset["coordination_score"] == 0.0


def test_periodic_coordination_tracker_rejects_constant_offset_with_tiny_jitter():
    rng = np.random.default_rng(7)
    tracker = PeriodicCoordinationTracker()
    result = None
    for values in 1.0 + rng.normal(0.0, 1e-7, size=(64, 6)):
        result = tracker.update(values, x_velocity=8.0)

    assert result["coordination_motion_gate"] == 0.0
    assert result["coordination_score"] == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window_size": 16, "segment_size": 32},
        {"dt": 0.0},
        {"min_frequency_hz": 5.0, "max_frequency_hz": 0.5},
        {"speed_min": 8.0, "speed_full": 8.0},
        {"motion_rms_full": 0.0},
        {"motion_rms_min": -0.1},
        {"motion_rms_min": 1.0, "motion_rms_full": 1.0},
        {"speed_ema_alpha": 0.0},
    ],
)
def test_periodic_coordination_tracker_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        PeriodicCoordinationTracker(**kwargs)


def test_periodic_coordination_tracker_requires_six_finite_joint_velocities():
    tracker = PeriodicCoordinationTracker()

    with pytest.raises(ValueError, match="six"):
        tracker.update(np.zeros(5), x_velocity=8.0)
    with pytest.raises(ValueError, match="finite"):
        tracker.update([0, 0, 0, 0, 0, np.nan], x_velocity=8.0)


class ConstantModel:
    def predict(self, observation, deterministic=True):
        assert deterministic is True
        return np.array([0.25, -0.25], dtype=np.float32), None


class TwoStepEnv:
    def __init__(self, truncate=False):
        self.truncate = truncate
        self.step_index = 0
        self.reset_seed = None

    def reset(self, *, seed=None, options=None):
        self.step_index = 0
        self.reset_seed = seed
        return np.array([0.0], dtype=np.float32), {"x_position": 0.0}

    def step(self, action):
        self.step_index += 1
        done = self.step_index == 2
        info = {
            "x_position": float(self.step_index),
            "x_velocity": 2.5,
            "reward_forward": 1.5,
        }
        return (
            np.array([self.step_index], dtype=np.float32),
            1.0,
            done and not self.truncate,
            done and self.truncate,
            info,
        )

    def close(self):
        pass


class ConstantRewardEnv(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(1,), dtype=np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        return np.zeros(1, dtype=np.float32), 5.0, False, False, {"source": "env"}


class PitchedConstantRewardEnv(ConstantRewardEnv):
    def __init__(self, pitch):
        self.data = SimpleNamespace(qpos=np.array([0.0, 0.0, pitch]))


class CoordinatedConstantRewardEnv(ConstantRewardEnv):
    def __init__(self):
        self.step_index = 0
        self.data = SimpleNamespace(qvel=np.zeros(9), qpos=np.zeros(3))

    def reset(self, *, seed=None, options=None):
        self.step_index = 0
        self.data.qvel[:] = 0.0
        return super().reset(seed=seed, options=options)

    def step(self, action):
        time = self.step_index * 0.05
        phases = (0.0, 0.3, 0.6)
        back = [np.sin(2 * np.pi * 2.5 * time + phase) for phase in phases]
        front = [
            np.sin(2 * np.pi * 2.5 * time + phase + np.pi) for phase in phases
        ]
        self.data.qvel[3:9] = np.asarray(back + front)
        self.step_index += 1
        return np.zeros(1, dtype=np.float32), 5.0, False, False, {
            "source": "env",
            "x_velocity": 8.0,
        }


class CoordinatedEpisodeEnv(CoordinatedConstantRewardEnv):
    def step(self, action):
        observation, reward, _, truncated, info = super().step(action)
        return observation, reward, self.step_index >= 64, truncated, info

    def close(self):
        pass


class PoseTwoStepEnv(TwoStepEnv):
    def __init__(self, pitch, torso_height):
        super().__init__()
        self.data = SimpleNamespace(
            qpos=np.array([0.0, 0.0, pitch]),
            body=lambda name: SimpleNamespace(
                xpos=np.array([0.0, 0.0, torso_height])
            ),
        )

    @property
    def unwrapped(self):
        return self


def test_action_smoothness_wrapper_penalizes_only_changes_after_first_action():
    env = ActionSmoothnessRewardWrapper(ConstantRewardEnv(), coefficient=0.1)
    env.reset(seed=1)

    _, first_reward, _, _, first_info = env.step(
        np.array([1.0, -1.0], dtype=np.float32)
    )
    _, second_reward, _, _, second_info = env.step(
        np.array([-1.0, 1.0], dtype=np.float32)
    )

    assert first_reward == 5.0
    assert first_info["task_reward"] == 5.0
    assert first_info["action_smoothness_cost"] == 0.0
    assert first_info["action_smoothness_penalty"] == 0.0
    assert second_info["action_smoothness_cost"] == pytest.approx(4.0)
    assert second_info["action_smoothness_penalty"] == pytest.approx(0.4)
    assert second_reward == pytest.approx(4.6)
    assert second_info["training_reward"] == pytest.approx(4.6)
    assert second_info["source"] == "env"


def test_action_smoothness_wrapper_reset_does_not_link_episodes():
    env = ActionSmoothnessRewardWrapper(ConstantRewardEnv(), coefficient=0.3)
    env.reset(seed=1)
    env.step(np.array([1.0, 1.0], dtype=np.float32))
    env.reset(seed=2)

    _, reward, _, _, info = env.step(np.array([-1.0, -1.0], dtype=np.float32))

    assert reward == 5.0
    assert info["action_smoothness_penalty"] == 0.0


def test_coordination_wrapper_adds_bounded_bonus_after_history_warmup():
    env = ActionSmoothnessRewardWrapper(
        CoordinatedConstantRewardEnv(),
        coefficient=0.0,
        coordination_coefficient=0.1,
    )
    env.reset(seed=1)

    for _ in range(64):
        _, reward, _, _, info = env.step(np.zeros(2, dtype=np.float32))

    assert 0.0 < info["coordination_score"] <= 1.0
    assert info["coordination_bonus"] == pytest.approx(
        0.1 * info["coordination_score"]
    )
    assert reward == pytest.approx(5.0 + info["coordination_bonus"])


def test_coordination_wrapper_reset_clears_history():
    env = ActionSmoothnessRewardWrapper(
        CoordinatedConstantRewardEnv(),
        coefficient=0.0,
        coordination_coefficient=0.1,
    )
    env.reset(seed=1)
    for _ in range(64):
        env.step(np.zeros(2, dtype=np.float32))

    env.reset(seed=2)
    _, reward, _, _, info = env.step(np.zeros(2, dtype=np.float32))

    assert info["coordination_score"] == 0.0
    assert info["coordination_bonus"] == 0.0
    assert reward == 5.0


@pytest.mark.parametrize(
    "pitch,expected_cost,expected_reward",
    [
        (0.0, 0.0, 5.0),
        (np.pi / 2, 1.0, 4.5),
        (np.pi, 2.0, 4.0),
    ],
)
def test_torso_upright_penalty_distinguishes_upright_tilted_and_inverted(
    pitch, expected_cost, expected_reward
):
    env = ActionSmoothnessRewardWrapper(
        PitchedConstantRewardEnv(pitch),
        coefficient=0.0,
        torso_upright_coefficient=0.5,
    )
    env.reset(seed=1)

    _, reward, _, _, info = env.step(np.array([0.0, 0.0], dtype=np.float32))

    assert info["torso_pitch"] == pytest.approx(pitch)
    assert info["torso_upright_cost"] == pytest.approx(expected_cost)
    assert info["torso_upright_penalty"] == pytest.approx(0.5 * expected_cost)
    assert reward == pytest.approx(expected_reward)


def test_evaluation_records_torso_pose_without_changing_task_return():
    episodes, steps = evaluate_policy_episodes(
        ConstantModel(),
        lambda: PoseTwoStepEnv(pitch=np.pi / 3, torso_height=0.4),
        n_episodes=1,
        seed_start=123,
        condition="default",
        checkpoint_step=50_000,
    )

    assert episodes[0]["return"] == 2.0
    assert episodes[0]["mean_abs_torso_pitch"] == pytest.approx(np.pi / 3)
    assert episodes[0]["mean_torso_upright_cost"] == pytest.approx(0.5)
    assert episodes[0]["upside_down_fraction"] == 0.0
    assert episodes[0]["mean_torso_height"] == pytest.approx(0.4)
    assert steps[0]["torso_pitch"] == pytest.approx(np.pi / 3)
    assert steps[0]["torso_height"] == pytest.approx(0.4)


def test_evaluation_records_periodic_coordination_components():
    episodes, steps = evaluate_policy_episodes(
        ConstantModel(),
        CoordinatedEpisodeEnv,
        n_episodes=1,
        seed_start=123,
        condition="default",
        checkpoint_step=50_000,
    )

    assert steps[-1]["coordination_frequency_score"] > 0.7
    assert steps[-1]["coordination_phase_score"] > 0.9
    assert steps[-1]["coordination_score"] > 0.5
    assert episodes[0]["mean_coordination_score"] > 0.0
    assert episodes[0]["mean_coordination_frequency_score"] > 0.0
    assert episodes[0]["mean_coordination_phase_score"] > 0.0
    assert episodes[0]["mean_coordination_speed_gate"] == 1.0
    assert episodes[0]["mean_coordination_motion_gate"] > 0.0


@pytest.mark.parametrize("coefficient", [-0.1, np.nan, np.inf])
def test_action_smoothness_wrapper_rejects_invalid_coefficient(coefficient):
    with pytest.raises(ValueError, match="coefficient"):
        ActionSmoothnessRewardWrapper(ConstantRewardEnv(), coefficient=coefficient)


def test_make_env_zero_lambda_preserves_unwrapped_baseline_path():
    env = make_env(
        "HalfCheetah-v5",
        seed=0,
        reset_noise_scale=0.1,
        action_smoothness_lambda=0.0,
    )
    try:
        assert not isinstance(env, ActionSmoothnessRewardWrapper)
    finally:
        env.close()


def test_make_env_positive_coordination_lambda_installs_reward_wrapper():
    env = make_env(
        "HalfCheetah-v5",
        seed=0,
        reset_noise_scale=0.1,
        coordination_lambda=0.1,
    )
    try:
        assert isinstance(env, ActionSmoothnessRewardWrapper)
    finally:
        env.close()


def test_create_run_paths_never_overwrites_existing_run(tmp_path):
    first = create_run_paths(tmp_path, "baseline", seed=0, run_name="fixed")
    second = create_run_paths(tmp_path, "baseline", seed=0, run_name="fixed")

    assert first.root.name == "fixed"
    assert second.root.name == "fixed-01"
    assert first.root != second.root
    assert first.evaluations.is_dir()
    assert second.models.is_dir()


def test_evaluation_seeds_are_fixed_and_pairable():
    assert evaluation_seeds(20_000, 4) == [20_000, 20_001, 20_002, 20_003]


def test_evaluation_records_terminated_episode_and_missing_component_as_nan():
    episodes, steps = evaluate_policy_episodes(
        ConstantModel(),
        lambda: TwoStepEnv(truncate=False),
        n_episodes=1,
        seed_start=123,
        condition="default",
        checkpoint_step=50_000,
    )

    assert len(episodes) == 1
    assert episodes[0]["episode_seed"] == 123
    assert episodes[0]["episode_length"] == 2
    assert episodes[0]["return"] == 2.0
    assert episodes[0]["forward_reward"] == 3.0
    assert np.isnan(episodes[0]["control_cost"])
    assert episodes[0]["final_x_position"] == 2.0
    assert episodes[0]["mean_x_velocity"] == 2.5
    assert len(steps) == 2
    assert steps[-1]["terminated"] is True
    assert steps[-1]["truncated"] is False


def test_evaluation_treats_truncation_as_episode_end():
    episodes, steps = evaluate_policy_episodes(
        ConstantModel(),
        lambda: TwoStepEnv(truncate=True),
        n_episodes=1,
        seed_start=9,
        condition="default",
        checkpoint_step=0,
    )

    assert episodes[0]["episode_length"] == 2
    assert steps[-1]["terminated"] is False
    assert steps[-1]["truncated"] is True


def test_capture_manifest_writes_auditable_metadata(tmp_path):
    target = tmp_path / "manifest.json"
    manifest = capture_manifest(
        target,
        config={"env_id": "HalfCheetah-v5", "seed": 0},
        command=["python", "train_mujoco.py", "--seed", "0"],
    )

    saved = json.loads(target.read_text(encoding="utf-8"))
    assert saved == manifest
    assert manifest["config"]["env_id"] == "HalfCheetah-v5"
    assert manifest["software"]["gymnasium"]
    assert manifest["software"]["mujoco"]
    assert manifest["software"]["stable_baselines3"]
    assert manifest["hardware"]["platform"]
    assert manifest["command"][-1] == "0"


def test_video_environment_can_select_xml_tracking_camera():
    env = make_env(
        "HalfCheetah-v5",
        seed=0,
        reset_noise_scale=0.1,
        render_mode="rgb_array",
        camera_name="track",
    )
    try:
        env.reset(seed=0)
        frame = env.render()
        camera_id = env.unwrapped.mujoco_renderer.camera_id
        selected_name = env.unwrapped.model.camera(camera_id).name
    finally:
        env.close()

    assert frame.ndim == 3
    assert selected_name == "track"
