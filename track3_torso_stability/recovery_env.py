"""Short HalfCheetah recovery episodes initialized from saved inversion states."""

import gymnasium as gym
import numpy as np


MAX_STEPS = 100
UPRIGHT_STEPS = 10


class RecoveryEnv(gym.Wrapper):
    def __init__(self, env, positions, velocities):
        super().__init__(env)
        sim = self.unwrapped
        if (positions.shape != (len(velocities), sim.model.nq) or velocities.ndim != 2
                or velocities.shape[1] != sim.model.nv or len(positions) == 0):
            raise ValueError("Expected a nonempty collection of HalfCheetah physical states")
        self.positions = positions
        self.velocities = velocities
        self.pitch_index = int(sim.model.joint("rooty").qposadr[0])
        self.steps = 0
        self.upright = 0
        self.previous_alignment = 0.

    def reset(self, *, seed=None, options=None):
        _, info = super().reset(seed=seed)
        index = self.unwrapped.np_random.integers(len(self.positions)) if options is None else options["state_index"]
        position = self.positions[index].copy()
        position[0] = 0.
        self.unwrapped.set_state(position, self.velocities[index].copy())
        self.steps = 0
        self.upright = 0
        self.previous_alignment = float(np.cos(position[self.pitch_index]))
        return self.unwrapped._get_obs(), info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        self.steps += 1
        alignment = float(np.cos(self.unwrapped.data.qpos[self.pitch_index]))
        speed = float(info["x_velocity"])
        upright_motion = alignment >= np.sqrt(.5) and speed >= 1.
        self.upright = self.upright + 1 if upright_motion else 0
        success = self.upright >= UPRIGHT_STEPS
        reward = (
            2. * (alignment - self.previous_alignment) + .15 * alignment
            + .05 * np.clip(speed, 0., 3.) - .003 * np.square(action).sum() + 5. * success
        )
        self.previous_alignment = alignment
        return (obs, float(reward), terminated or success, truncated or (self.steps >= MAX_STEPS and not success),
                {**info, "recovery_success": success, "recovery_forward_velocity": speed})
