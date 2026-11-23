import unittest

import gymnasium as gym
import numpy as np

from root_height_observer import GatedRootHeightObserver, RootHeightObserver
from trajectory_metrics import DT


class ReplayObservations(gym.Env):
    dt = DT
    observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(17,), dtype=np.float64)
    action_space = gym.spaces.Box(-1.0, 1.0, shape=(6,), dtype=np.float64)

    def __init__(self, heights, velocities):
        self.observations = np.zeros((len(heights), 17), dtype=np.float64)
        self.observations[:, 0] = heights
        self.observations[:, 9] = velocities
        self.index = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.index = 0
        return self.observations[self.index].copy(), {}

    def step(self, action):
        self.index += 1
        return self.observations[self.index].copy(), 0.0, False, False, {}


class RootHeightObserverTests(unittest.TestCase):
    def test_predicts_height_using_both_velocity_samples(self):
        raw = ReplayObservations([0.7, 0.9], [0.8, 1.2])
        observer = RootHeightObserver(raw)
        reset, _ = observer.reset()
        np.testing.assert_array_equal(reset, raw.observations[0])
        observed, *_ = observer.step(np.zeros(6))
        self.assertAlmostEqual(observed[0], 0.75 + 0.35 * (0.9 - 0.75))
        np.testing.assert_array_equal(observed[1:], raw.observations[1, 1:])

    def test_gate_ignores_isolated_outliers(self):
        heights = [0.7] * 11 + [0.8] + [0.7] * 11
        raw = ReplayObservations(heights, np.zeros(len(heights)))
        observer = GatedRootHeightObserver(raw, threshold=0.02)
        observer.reset()
        for expected in raw.observations[1:]:
            observed, *_ = observer.step(np.zeros(6))
            np.testing.assert_array_equal(observed, expected)
            self.assertFalse(observer.gate.active)

    def test_gate_activates_recovers_and_resets(self):
        heights = [0.7, 0.76, 0.7, 0.76] + [0.76] * 10
        raw = ReplayObservations(heights, np.zeros(len(heights)))
        observer = GatedRootHeightObserver(raw, threshold=0.02)
        observer.reset()
        for index in range(1, 4):
            observed, *_ = observer.step(np.zeros(6))
            self.assertEqual(observer.gate.active, index == 3)
            np.testing.assert_array_equal(observed[1:], raw.observations[index, 1:])
        self.assertNotEqual(observed[0], heights[3])
        for _ in range(9):
            observer.step(np.zeros(6))
            self.assertTrue(observer.gate.active)
        observed, *_ = observer.step(np.zeros(6))
        self.assertFalse(observer.gate.active)
        np.testing.assert_array_equal(observed, raw.observations[-1])
        reset, _ = observer.reset()
        np.testing.assert_array_equal(reset, raw.observations[0])
        self.assertFalse(observer.gate.outliers)


if __name__ == "__main__":
    unittest.main()
