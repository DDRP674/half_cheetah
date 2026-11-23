"""Causal root-height estimate from the policy's measured height and vertical velocity."""

from collections import deque
import math

import gymnasium as gym

from trajectory_metrics import DT


HEIGHT_INDEX = 0
VERTICAL_VELOCITY_INDEX = 9
MEASUREMENT_GAIN = 0.35
DETECTION_WINDOW = 5
OUTLIERS_TO_ACTIVATE = 3
QUIET_STEPS_TO_DEACTIVATE = 10


def height_change(previous_velocity, velocity):
    return 0.5 * DT * (previous_velocity + velocity)


class RootHeightObserver(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        if self.observation_space.shape != (17,) or self.unwrapped.dt != DT:
            raise ValueError("Expected the HalfCheetah-v5 observation layout and control interval")
        self.height = None
        self.velocity = None

    def reset(self, *, seed=None, options=None):
        self.height = None
        self.velocity = None
        return super().reset(seed=seed, options=options)

    def observation(self, observation):
        height = float(observation[HEIGHT_INDEX])
        velocity = float(observation[VERTICAL_VELOCITY_INDEX])
        if self.height is None:
            self.height = height
        else:
            prediction = self.height + height_change(self.velocity, velocity)
            self.height = prediction + MEASUREMENT_GAIN * (height - prediction)
        self.velocity = velocity
        result = observation.copy()
        result[HEIGHT_INDEX] = self.height
        return result


class HeightNoiseGate:
    def __init__(self, threshold):
        if not math.isfinite(threshold) or threshold <= 0:
            raise ValueError("Expected a positive finite innovation threshold")
        self.threshold = threshold
        self.outliers = deque(maxlen=DETECTION_WINDOW)
        self.reset()

    def reset(self):
        self.outliers.clear()
        self.previous = None
        self.quiet_steps = 0
        self.active = False

    def observe(self, observation):
        height = float(observation[HEIGHT_INDEX])
        velocity = float(observation[VERTICAL_VELOCITY_INDEX])
        if self.previous is not None:
            previous_height, previous_velocity = self.previous
            outlier = abs(height - previous_height - height_change(previous_velocity, velocity)) > self.threshold
            self.outliers.append(outlier)
            self.quiet_steps = 0 if outlier else self.quiet_steps + 1
            if sum(self.outliers) >= OUTLIERS_TO_ACTIVATE:
                self.active = True
            elif self.quiet_steps >= QUIET_STEPS_TO_DEACTIVATE:
                self.active = False
        self.previous = height, velocity
        return self.active


class GatedRootHeightObserver(RootHeightObserver):
    def __init__(self, env, threshold):
        super().__init__(env)
        self.gate = HeightNoiseGate(threshold)

    def reset(self, *, seed=None, options=None):
        self.gate.reset()
        return super().reset(seed=seed, options=options)

    def observation(self, observation):
        active = self.gate.observe(observation)
        filtered = super().observation(observation)
        return filtered if active else observation
