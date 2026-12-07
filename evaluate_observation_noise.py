"""Evaluate frozen policies on fixed independent reset and observation noise seeds."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from stable_baselines3 import SAC
from baseline_core import make_env, evaluate_policy_episodes, append_csv_rows

p = argparse.ArgumentParser()
p.add_argument('--model', required=True)
p.add_argument('--output', required=True)
p.add_argument('--episodes', type=int, default=30)
p.add_argument('--seed', type=int, default=200000)
p.add_argument('--max-episode-steps', type=int, default=None)
a = p.parse_args()
out = Path(a.output)
out.mkdir(parents=True, exist_ok=False)
model = SAC.load(a.model, device='cpu')
rows = []
for reset in (0.1, 0.2):
    for std in (0.0, 0.05, 0.1):
        label = f'reset_{reset}_obs_{std}'
        eps, _ = evaluate_policy_episodes(model, lambda: make_env('HalfCheetah-v5', seed=a.seed, reset_noise_scale=reset, observation_noise_std=std), n_episodes=a.episodes, seed_start=a.seed, condition=label, checkpoint_step=model.num_timesteps, max_episode_steps=a.max_episode_steps)
        append_csv_rows(out / 'episodes.csv', eps)
        values = np.asarray([e['return'] for e in eps])
        rows.append({'condition': label, 'reset_noise': reset, 'observation_noise_std': std, 'n': len(values), 'mean_return': float(values.mean()), 'std_return': float(values.std(ddof=1)) if len(values)>1 else math.nan, 'mean_action_change_l2': float(np.mean([e['mean_action_change_l2'] for e in eps])), 'mean_control_cost': float(np.mean([e['control_cost'] for e in eps]))})
append_csv_rows(out / 'summary.csv', rows)
(out / 'config.json').write_text(json.dumps({'model': a.model, 'episodes':a.episodes, 'seed_start':a.seed, 'reset_noise': [0.1,0.2], 'observation_noise_std': [0.0,0.05,0.1], 'noise': 'independent zero-mean Gaussian in raw observation coordinates, including reset; separately seeded from environment with seed sequence [episode_seed,719337]', 'max_episode_steps':a.max_episode_steps}, indent=2))
