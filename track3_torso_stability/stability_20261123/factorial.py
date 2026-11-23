"""Fixed 500k from-scratch upright/noise factorial against archived controls."""
import argparse,hashlib,json
from pathlib import Path
from statistics import mean,stdev
import numpy as np
import evaluate

ARMS={'smooth_control':(0.,0.,0.),'upright':(.5,0.,0.),'noise':(0.,.05,0.),'upright_noise':(.5,.05,0.),'smooth_pitch':(0.,0.,.1),'pitch_upright':(.5,0.,.1)}
SEEDS=range(5); START=650000;N=60
CONDITIONS={'clean':(.1,0.),'reset_02':(.2,0.),'obs_005':(.1,.05),'obs_010':(.1,.10)}
CONTROL_ROOT=Path('/mnt/data/kaigeliang/half_cheetah_pitch_independent_20261123/from_scratch/results')

def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def model(root,arm,seed):
 if arm in ('smooth_control','smooth_pitch'):
  return CONTROL_ROOT/arm/f'seed_{seed}'/f'from-scratch-seed-{seed}'/'models/final_model.zip'
 return root/'results'/arm/f'seed_{seed}'/f'factorial-seed-{seed}'/'models/final_model.zip'
def prepare(root):
 controls={}
 for arm in ('smooth_control','smooth_pitch'):
  controls[arm]=[]
  for seed in SEEDS:
   path=model(root,arm,seed);rec=json.loads((path.parent.parent/'pitch_study_receipt.json').read_text());h=sha(path)
   if rec['model_sha256']!=h or rec['seed']!=seed or rec['training_steps']!=500000:raise ValueError('control changed')
   controls[arm].append({'path':str(path),'sha256':h})
 files=['factorial.py','variant_train.py','test_interventions.py','evaluate.py','trajectory_metrics.py','train.py']
 protocol={'scope':'from-scratch exploratory design; all seeds 0-4 are development because their previous trajectories were observed','budget_steps':500000,'device':'cpu','seed_list':list(SEEDS),'smoothness_weight':.3,'arms':{k:{'upright':v[0],'observation_noise_std':v[1],'pitch_rate':v[2]} for k,v in ARMS.items()},'controls':controls,'episode_range':[START,START+N-1],'conditions':CONDITIONS,'eval_reward':'original unmodified task reward','training_noise':'independent Gaussian σ=.05 on each observation coordinate including reset','upright_cost':'0.5*(1-cos(physical pitch)) per step','pitch_cost':'0.1*min(abs(physical pitch rate),4)^2 per step','selection':'exploratory: compare factorial effects per seed; any selected approach requires independent newly trained seeds and fresh episodes before confirmation','source_sha256':{f:sha(Path(__file__).with_name(f)) for f in files}}
 p=root/'protocol.json'
 if p.exists():raise FileExistsError(p)
 p.write_text(json.dumps(protocol,indent=2)+'\n')
def evaluate_one(root,arm,seed):
 protocol=json.loads((root/'protocol.json').read_text());path=model(root,arm,seed);h=sha(path)
 if arm in ('smooth_control','smooth_pitch'):
  if h!=protocol['controls'][arm][seed]['sha256']:raise ValueError('control checkpoint mismatch')
 else:
  rec=json.loads((path.parent.parent/'variant_receipt.json').read_text());u,n,p=ARMS[arm]
  expected={'seed':seed,'arm':arm,'steps':500000,'upright_weight':u,'training_observation_noise_std':n,'pitch_rate_weight':p,'pitch_rate_cap':4.,'action_smoothness_weight':.3,'model_sha256':h,'implementation_sha256':protocol['source_sha256']['variant_train.py'],'baseline_train_sha256':'0c338eb64f48077477ce1c779b7cb1ca033a56f0f342d7f577f7ee6e387bdd16'}
  if any(rec[k]!=v for k,v in expected.items()):raise ValueError(f'bad training receipt {arm} seed {seed}')
 evaluate.evaluate_checkpoint(root/'evaluation_data',arm,seed,(path,h,500000),episode_start=START,episode_count=N,conditions=CONDITIONS)
def finish(root):
 protocol=json.loads((root/'protocol.json').read_text());out={'episode_range':[START,START+N-1],'arms':{},'seed_results':[]}
 for seed in SEEDS:
  cell={'seed':seed,'groups':{}}
  for arm in ARMS:
   cell['groups'][arm]={};h=sha(model(root,arm,seed))
   for cond,(reset,noise) in CONDITIONS.items():
    f=root/'evaluation_data/evaluation'/f'{arm}-seed{seed}-{cond}.json';d=json.loads(f.read_text());r=d['episodes'];z=f.with_suffix('.npz')
    spec={'condition':cond,'checkpoint_step':500000,'reset_noise_scale':reset,'base_observation_noise_std':noise,'wraps_environment':False,'wraps_policy':False}
    if d['evaluation_spec']!=spec or d['model_sha256']!=h or d['trace_sha256']!=sha(z) or [x['episode_seed'] for x in r]!=list(range(START,START+N)):raise ValueError(f'bad eval {f}')
    if any(abs(x['return']-(x['forward_reward']-x['control_cost']))>1e-7 for x in r):raise ValueError('reward decomposition')
    cell['groups'][arm][cond]={'mean_return':mean(x['return'] for x in r),'mean_speed':mean(x['mean_x_velocity'] for x in r),'inversions':sum(x['upside_down_fraction']>.1 for x in r),'mean_episode_pitch_p90':mean(x['pitch_abs_p90_deg'] for x in r),'mean_upright_forward_fraction':mean(x['upright_forward_fraction'] for x in r),'mean_action_change_l2':mean(x['mean_action_change_l2'] for x in r),'model_sha256':h}
  out['seed_results'].append(cell)
 for arm in ARMS:
  out['arms'][arm]={}
  for cond in CONDITIONS:
   rows=[r['groups'][arm][cond] for r in out['seed_results']]
   out['arms'][arm][cond]={'return_mean':mean(x['mean_return'] for x in rows),'return_seed_sd':stdev(x['mean_return'] for x in rows),'speed_mean':mean(x['mean_speed'] for x in rows),'inversions':sum(x['inversions'] for x in rows),'mean_episode_pitch_p90':mean(x['mean_episode_pitch_p90'] for x in rows),'upright_forward_fraction':mean(x['mean_upright_forward_fraction'] for x in rows)}
 path=root/'factorial_summary.json';path.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(out['arms'],indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('command',choices=('prepare','evaluate','summarize'));p.add_argument('root',type=Path);p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--arm',choices=ARMS);a=p.parse_args()
 if a.command=='prepare':prepare(a.root)
 elif a.command=='evaluate':evaluate_one(a.root,a.arm,a.seed)
 else:finish(a.root)
