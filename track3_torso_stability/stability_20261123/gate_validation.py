"""New-policy validation of the already-selected clean-calibrated gate."""
import argparse,hashlib,json
from pathlib import Path
from statistics import mean,stdev
import numpy as np
from stable_baselines3 import SAC
from baseline.baseline_core import evaluate_policy_episodes,make_env
from gated_observer import Innovations,GatedHeight
import evaluate
SEEDS=(5,6,7);GROUPS=('smooth_control','smooth_pitch');START=653100;N=60;CALIB=652500;CALIB_N=8
CONDITIONS={'clean':(.1,0.),'reset_02':(.2,0.),'obs_005':(.1,.05),'obs_010':(.1,.10)}
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def model(root,g,s):return root/'validation/results'/g/f'seed_{s}'/f'factorial-seed-{s}'/'models/final_model.zip'
def require_locked(root):
 if not (root/'selection.json').exists():raise RuntimeError('lock development selection before accessing validation data')
def calibrate(root,g,s):
 require_locked(root);path=model(root,g,s);receipt=json.loads((path.parent.parent/'variant_receipt.json').read_text());protocol=json.loads((root/'validation_protocol.json').read_text())
 if receipt['model_sha256']!=sha(path) or receipt['seed']!=s or receipt['arm']!=g or receipt['steps']!=500000 or receipt['implementation_sha256']!=protocol['source_sha256']['variant_train.py']:raise ValueError('validation model receipt')
 policy=SAC.load(path,device='cpu');residuals=[]
 evaluate_policy_episodes(policy,lambda:Innovations(make_env('HalfCheetah-v5',seed=CALIB,reset_noise_scale=.1),residuals),n_episodes=CALIB_N,seed_start=CALIB,condition='clean_calibration',checkpoint_step=500000)
 data={'seed':s,'group':g,'model_sha256':sha(path),'episode_range':[CALIB,CALIB+CALIB_N-1],'sample_count':len(residuals),'quantile':.999,'threshold':max(.01,float(np.quantile(residuals,.999)))}
 output=root/'gate_validation_calibration';output.mkdir(exist_ok=True);(output/f'{g}-{s}.json').write_text(json.dumps(data,indent=2)+'\n')
def prepare(root):
 require_locked(root);models={}
 for g in GROUPS:
  models[g]={}
  for s in SEEDS:
   p=model(root,g,s);c=root/'gate_validation_calibration'/f'{g}-{s}.json';d=json.loads(c.read_text())
   if d['model_sha256']!=sha(p):raise ValueError('calibration mismatch')
   models[g][str(s)]={'path':str(p.resolve()),'sha256':sha(p),'threshold':d['threshold'],'calibration_sha256':sha(c)}
 data={'models':models,'conditions':CONDITIONS,'episode_range':[START,START+N-1],'calibration_episode_range':[CALIB,CALIB+CALIB_N-1],'validation_seeds':SEEDS,'selection_sha256':sha(root/'selection.json'),'gate_protocol_sha256':sha(root/'gate_protocol.json'),'implementation_sha256':sha(Path(__file__)),'interpretation':'new independent training seeds and new episodes; gate chosen after development data; calibrated individually from clean observations'}
 path=root/'gate_validation_protocol.json'
 if path.exists():raise FileExistsError(path)
 path.write_text(json.dumps(data,indent=2)+'\n')
def run(root,g,s,kind):
 p=json.loads((root/'gate_validation_protocol.json').read_text());e=p['models'][g][str(s)];path=Path(e['path'])
 if sha(path)!=e['sha256']:raise ValueError('model mismatch')
 wrap=None if kind=='raw' else lambda env:GatedHeight(env,e['threshold'])
 evaluate.evaluate_checkpoint(root/'gate_validation',f'{g}_{kind}',s,(path,e['sha256'],500000),episode_start=START,episode_count=N,conditions=CONDITIONS,wrap_env=wrap)
def finish(root):
 p=json.loads((root/'gate_validation_protocol.json').read_text());out={'groups':{}}
 for g in GROUPS:
  out['groups'][g]={}
  for kind in ('raw','gate'):
   out['groups'][g][kind]={}
   for cond,(reset,noise) in CONDITIONS.items():
    cells=[]
    for s in SEEDS:
     f=root/'gate_validation/evaluation'/f'{g}_{kind}-seed{s}-{cond}.json';d=json.loads(f.read_text());rows=d['episodes'];e=p['models'][g][str(s)];spec={'condition':cond,'checkpoint_step':500000,'reset_noise_scale':reset,'base_observation_noise_std':noise,'wraps_environment':kind=='gate','wraps_policy':False}
     if d['model_sha256']!=e['sha256'] or sha(Path(e['path']))!=e['sha256'] or d['trace_sha256']!=sha(f.with_suffix('.npz')) or d['evaluation_spec']!=spec or [x['episode_seed'] for x in rows]!=list(range(START,START+N)):raise ValueError(f'bad validation {f}')
     if any(abs(x['return']-(x['forward_reward']-x['control_cost']))>1e-7 for x in rows):raise ValueError('reward mismatch')
     cells.append({'seed':s,'return':mean(x['return'] for x in rows),'inversions':sum(x['upside_down_fraction']>.1 for x in rows)})
    out['groups'][g][kind][cond]={'mean_return':mean(x['return'] for x in cells),'seed_sd':stdev(x['return'] for x in cells),'inversions':sum(x['inversions'] for x in cells),'per_seed':cells}
 (root/'gate_validation/summary.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('command',choices=('calibrate','prepare','evaluate','summarize'));p.add_argument('root',type=Path);p.add_argument('--group',choices=GROUPS);p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--kind',choices=('raw','gate'));a=p.parse_args()
 if a.command=='calibrate':calibrate(a.root,a.group,a.seed)
 elif a.command=='prepare':prepare(a.root)
 elif a.command=='evaluate':run(a.root,a.group,a.seed,a.kind)
 else:finish(a.root)
