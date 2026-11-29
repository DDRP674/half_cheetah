"""Forecast whether the primary actor will recover from an inverted observation."""

import math

import mujoco
import numpy as np

from recovery_env import MAX_STEPS, UPRIGHT_STEPS
from trajectory_metrics import DT


FORECAST_NOISE_LEVELS = (0., .05, .10)


def self_recovery_forecast(env, policy, observation, seed):
    sim = env.unwrapped
    model = sim.model
    pitch = int(model.joint("rooty").qposadr[0])
    if model.nq != 9 or model.nv != 9 or observation.shape != (17,) or sim.dt != DT:
        raise ValueError("Expected the HalfCheetah-v5 observation and dynamics layout")
    replica = mujoco.MjData(model)
    position = np.r_[0., observation[:8]]
    velocity = observation[8:]
    random = np.random.default_rng(seed)
    forecasts = []
    for std in FORECAST_NOISE_LEVELS:
        mujoco.mj_resetData(model, replica)
        replica.qpos[:] = position
        replica.qvel[:] = velocity
        mujoco.mj_forward(model, replica)
        consecutive = 0
        recovered_at = None
        for step in range(1, MAX_STEPS + 1):
            previous = replica.qpos[0]
            measured = np.concatenate((replica.qpos[1:], replica.qvel))
            if std:
                measured += random.normal(0., std, size=measured.shape)
            replica.ctrl[:] = policy.predict(measured, deterministic=True)[0]
            mujoco.mj_step(model, replica, nstep=sim.frame_skip)
            speed = (replica.qpos[0] - previous) / DT
            upright = math.cos(replica.qpos[pitch]) >= math.sqrt(.5) and speed >= 1.
            consecutive = consecutive + 1 if upright else 0
            if consecutive >= UPRIGHT_STEPS:
                recovered_at = step
                break
        forecasts.append(recovered_at)
    return forecasts
