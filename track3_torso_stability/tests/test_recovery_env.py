from types import SimpleNamespace
import unittest

import gymnasium as gym
import numpy as np

from recovery_env import MAX_STEPS, UPRIGHT_STEPS, RecoveryEnv


class FakeCheetah(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(17,), dtype=np.float64)
    action_space = gym.spaces.Box(-1., 1., shape=(6,), dtype=np.float64)

    def __init__(self):
        self.model = SimpleNamespace(nq=9, nv=9, joint=lambda name: SimpleNamespace(qposadr=[2]))
        self.data = SimpleNamespace(qpos=np.zeros(9), qvel=np.zeros(9))
        self.post_step_pitch = 0.
        self.forward_speed = 1.2

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self._get_obs(), {}

    def set_state(self, position, velocity):
        self.data.qpos, self.data.qvel = position, velocity

    def _get_obs(self):
        return np.concatenate((self.data.qpos[1:], self.data.qvel))

    def step(self, action):
        self.data.qpos[2] = self.post_step_pitch
        return self._get_obs(), 0., False, False, {"x_velocity": self.forward_speed}


class RecoveryEnvTests(unittest.TestCase):
    def setUp(self):
        self.base = FakeCheetah()
        positions = np.zeros((1, 9))
        positions[0, 0] = 25.
        positions[0, 2] = np.pi
        self.env = RecoveryEnv(self.base, positions, np.zeros((1, 9)))
        self.env.reset(seed=7, options={"state_index": 0})
        self.action = np.zeros(6)

    def test_restores_snapshot_and_requires_consecutive_upright_forward_frames(self):
        self.assertEqual(self.base.data.qpos[0], 0.)
        self.assertEqual(self.base.data.qpos[2], np.pi)
        for _ in range(UPRIGHT_STEPS - 1):
            _, _, terminated, truncated, info = self.env.step(self.action)
            self.assertFalse(terminated or truncated or info["recovery_success"])
        self.base.forward_speed = .9
        self.env.step(self.action)
        self.base.forward_speed = 1.2
        for _ in range(UPRIGHT_STEPS - 1):
            self.assertFalse(self.env.step(self.action)[2])
        _, _, terminated, truncated, info = self.env.step(self.action)
        self.assertTrue(terminated and info["recovery_success"])
        self.assertFalse(truncated)

    def test_failure_truncates_at_horizon_and_reset_clears_state(self):
        self.base.post_step_pitch = np.pi
        for _ in range(MAX_STEPS - 1):
            _, _, terminated, truncated, _ = self.env.step(self.action)
            self.assertFalse(terminated or truncated)
        _, _, terminated, truncated, info = self.env.step(self.action)
        self.assertFalse(terminated or info["recovery_success"])
        self.assertTrue(truncated)
        self.env.reset(seed=7, options={"state_index": 0})
        self.assertEqual(self.env.steps, 0)
        self.assertEqual(self.env.upright, 0)


if __name__ == "__main__":
    unittest.main()
