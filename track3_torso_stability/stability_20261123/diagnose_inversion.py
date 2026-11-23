"""Replay original clean episodes and audit transition into sustained inversion."""
import csv, hashlib,json,sys
from pathlib import Path
from statistics import mean
import numpy as np
from stable_baselines3 import SAC
from baseline.baseline_core import make_env,evaluate_policy_episodes

def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
source=Path('/mnt/data/kaigeliang/half_cheetah_pitch_independent_20261123/from_scratch');out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
cases=[];curves=[]
for group in ('smooth_control','smooth_pitch'):
 for seed in range(5):
  run=source/'results'/group/f'seed_{seed}'/f'from-scratch-seed-{seed}'
  checkpoint=run/'models/final_model.zip';rec=json.loads((run/'pitch_study_receipt.json').read_text())
  if sha(checkpoint)!=rec['model_sha256']:raise ValueError('model hash changed')
  with (run/'evaluations/checkpoints.csv').open() as f:
   for row in csv.DictReader(f):
    if row['condition']=='default':curves.append({'group':group,'seed':seed,'step':int(row['checkpoint_step']),'inverted_fraction':float(row['mean_upside_down_fraction']),'return':float(row['mean_return']),'speed':float(row['mean_x_velocity'])})
  if (group,seed) not in [('smooth_control',1),('smooth_pitch',4)]:continue
  eval_file=source/'evaluation'/f'{group}-seed{seed}-clean.json';archived=json.loads(eval_file.read_text()); model=SAC.load(checkpoint,device='cpu')
  for i in range(3):
   episode=640000+i;episodes,steps=evaluate_policy_episodes(model,lambda:make_env('HalfCheetah-v5',seed=episode,reset_noise_scale=.1),n_episodes=1,seed_start=episode,condition='clean',checkpoint_step=500000)
   ref=archived['episodes'][i]; got=episodes[0]
   for key in ('return','forward_reward','control_cost','upside_down_fraction'):
    if not np.isclose(ref[key],got[key],atol=1e-9,rtol=0):raise ValueError(f'replay differs {key}')
   inv=np.array([np.cos(x['torso_pitch'])<0 for x in steps]); starts=np.flatnonzero(np.convolve(inv.astype(int),np.ones(10,dtype=int),'valid')==10)
   first=int(starts[0]) if len(starts) else None
   costs=np.array([.3*x['action_delta_l2']**2/6 if np.isfinite(x['action_delta_l2']) else 0 for x in steps]);upright=np.array([.5*x['torso_upright_cost'] for x in steps]); rewards=np.array([x['reward'] for x in steps]);speed=np.array([x['x_velocity'] for x in steps])
   cases.append({'group':group,'training_seed':seed,'episode_seed':episode,'model_sha256':rec['model_sha256'],'archived_episode_sha256':sha(eval_file),'return':got['return'],'forward_reward':got['forward_reward'],'control_cost':got['control_cost'],'first_10_step_inversion_s':None if first is None else round((first+1)*.05,2),'inversion_fraction':float(inv.mean()),'inverted_speed':float(speed[inv].mean()) if inv.any() else None,'inverted_task_reward':float(rewards[inv].sum()),'original_task_reward_sum':float(rewards.sum()),'smooth_penalty_sum':float(costs.sum()),'hypothetical_upright_cost_sum':float(upright.sum()),'upright_cost_caveat':'counterfactual score of frozen trajectory, not outcome of training with the penalty'})
summary={'cases':cases,'checkpoint_curves':curves,'note':'observational replay plus frozen-trajectory cost accounting; not causal proof of learning mechanism'}
(out/'diagnosis.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');print(json.dumps(cases,indent=2))
