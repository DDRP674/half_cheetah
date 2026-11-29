"""Fixed independent five-seed replication of already-selected candidates."""
import argparse,hashlib,json
from pathlib import Path
from statistics import mean,stdev
import numpy as np
from stable_baselines3 import SAC
from baseline.baseline_core import evaluate_policy_episodes,make_env
from gated_observer import Innovations,GatedHeight
import evaluate
ROOT=Path('/mnt/data/kaigeliang/half_cheetah_replication_20261123')
OLD=Path('/mnt/data/kaigeliang/half_cheetah_stability_20261123')
ARMS={'smooth_control':(0.,0.,0.),'upright':(.5,0.,0.),'smooth_pitch':(0.,0.,.1),'pitch_upright':(.5,0.,.1)}
SEEDS=range(8,13);CONDS={'clean':(.1,0.),'reset_02':(.2,0.),'obs_005':(.1,.05),'obs_010':(.1,.1)};START=654000;N=60;CAL=653500

def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def model(a,s):return ROOT/'results'/a/f'seed_{s}'/f'factorial-seed-{s}'/'models/final_model.zip'
def protocol():
 p=json.loads((ROOT/'protocol.json').read_text())
 if sha(OLD/'selection.json')!=p['selection_sha256'] or sha(Path(__file__))!=p['replication_source_sha256']:raise ValueError('frozen inputs changed')
 for f,h in p['source_sha256'].items():
  if sha(OLD/'source'/f)!=h:raise ValueError('source changed: '+f)
 return p
def evaluate_one(a,s):
 p=protocol();path=model(a,s);rec=json.loads((path.parent.parent/'variant_receipt.json').read_text());u,n,pr=ARMS[a]
 expected={'seed':s,'arm':a,'steps':500000,'upright_weight':u,'training_observation_noise_std':n,'pitch_rate_weight':pr,'pitch_rate_cap':4.,'action_smoothness_weight':.3,'model_sha256':sha(path),'implementation_sha256':p['source_sha256']['variant_train.py']}
 if any(rec[k]!=v for k,v in expected.items()):raise ValueError('bad receipt')
 ck=(path,sha(path),500000)
 evaluate.evaluate_checkpoint(ROOT/'raw',a,s,ck,episode_start=START,episode_count=N,conditions=CONDS)
 if a in ('smooth_control','smooth_pitch'):
  data=[];policy=SAC.load(path,device='cpu')
  evaluate_policy_episodes(policy,lambda:Innovations(make_env('HalfCheetah-v5',seed=CAL,reset_noise_scale=.1),data),n_episodes=8,seed_start=CAL,condition='clean_calibration',checkpoint_step=500000)
  threshold=max(.01,float(np.quantile(data,.999)));(ROOT/'calibration').mkdir(exist_ok=True)
  (ROOT/'calibration'/f'{a}-{s}.json').write_text(json.dumps({'model_sha256':sha(path),'seed':s,'arm':a,'episodes':[CAL,CAL+7],'threshold':threshold,'count':len(data)},indent=2)+'\n')
  evaluate.evaluate_checkpoint(ROOT/'gate',a,s,ck,episode_start=START,episode_count=N,conditions=CONDS,wrap_env=lambda env:GatedHeight(env,threshold))
def summarize():
 protocol();out={'arms':{},'gate':{},'seed_results':{},'episode_range':[START,START+N-1]}
 for kind in ('raw','gate'):
  arms=ARMS if kind=='raw' else ('smooth_control','smooth_pitch')
  for a in arms:
   cells={}
   for cond,(reset,noise) in CONDS.items():
    rows=[]
    for s in SEEDS:
     path=model(a,s);f=ROOT/kind/'evaluation'/f'{a}-seed{s}-{cond}.json';d=json.loads(f.read_text());eps=d['episodes'];spec={'condition':cond,'checkpoint_step':500000,'reset_noise_scale':reset,'base_observation_noise_std':noise,'wraps_environment':kind=='gate','wraps_policy':False}
     if d['evaluation_spec']!=spec or d['model_sha256']!=sha(path) or d['trace_sha256']!=sha(f.with_suffix('.npz')) or [x['episode_seed'] for x in eps]!=list(range(START,START+N)):raise ValueError(f'bad evaluation {f}')
     if any(abs(x['return']-(x['forward_reward']-x['control_cost']))>1e-7 for x in eps):raise ValueError('reward mismatch')
     rows.append({'seed':s,'mean_return':mean(x['return'] for x in eps),'inversions':sum(x['upside_down_fraction']>.1 for x in eps)})
    cells[cond]={'mean_return':mean(x['mean_return'] for x in rows),'seed_sd':stdev(x['mean_return'] for x in rows),'inversions':sum(x['inversions'] for x in rows),'per_seed':rows}
   out['arms' if kind=='raw' else 'gate'][a]=cells
 (ROOT/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('command',choices=('evaluate','summarize'));p.add_argument('--arm',choices=ARMS);p.add_argument('--seed',type=int,choices=SEEDS);a=p.parse_args()
 if a.command=='evaluate':evaluate_one(a.arm,a.seed)
 else:summarize()
