"""Audit all episode records and directly replay full-noise outcomes."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from stable_baselines3 import SAC
from baseline.baseline_core import make_env,evaluate_policy_episodes
root=Path(sys.argv[1]);summary=json.loads((root/'noise_masks/summary.json').read_text());proto=summary['protocol'];n=0
for item in summary['seed_results']:
 seed=item['training_seed'];group=item['group'];entry=proto['models'][group][seed];p=Path(entry['path'])
 with p.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
 if sha!=item['model_sha256'] or sha!=entry['sha256']:raise ValueError('model hash')
 policy=SAC.load(p,device='cpu')
 for cell in item['cells']:
  rows=cell['episode_records'];
  if [r['episode_seed'] for r in rows]!=list(range(651000,651030)):raise ValueError('episode seeds')
  if any(abs(r['return']-(r['forward_reward']-r['control_cost']))>1e-7 for r in rows):raise ValueError('reward')
  if cell['mode']=='full':
   std=cell['std'];fresh,_=evaluate_policy_episodes(policy,lambda:make_env('HalfCheetah-v5',seed=651000,reset_noise_scale=.1,observation_noise_std=std),n_episodes=1,seed_start=651000,condition='full',checkpoint_step=500000)
   for k in ('return','mean_x_velocity','upside_down_fraction'):
    if not np.isclose(fresh[0][k],rows[0][k],rtol=0,atol=1e-9):raise ValueError(f'full replay mismatch {group} {seed} {std} {k}')
  n+=len(rows)
print(f'Audited {n} masked-noise episode records, original rewards and full-noise replay for 20 model/level cells')
