"""Calibrate and screen a causal kinematics-residual gate for height filtering."""
import argparse,collections,hashlib,json
from pathlib import Path
from statistics import mean,stdev
import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC
from baseline.baseline_core import make_env,evaluate_policy_episodes
import evaluate
from observer_screen import HeightObserver
GROUPS=('smooth_control','smooth_pitch');SEEDS=range(5);CONDITIONS={'clean':(.1,0.),'reset_02':(.2,0.),'obs_005':(.1,.05),'obs_010':(.1,.10)};CALIB_START=652200;CALIB_N=8;START=652300;N=30
SOURCE=Path('/mnt/data/kaigeliang/half_cheetah_pitch_independent_20261123/from_scratch')
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def model(g,s):return SOURCE/'results'/g/f'seed_{s}'/f'from-scratch-seed-{s}'/'models/final_model.zip'
class Innovations(gym.ObservationWrapper):
 def __init__(self,env,buffer):super().__init__(env);self.buffer=buffer;self.previous=None
 def reset(self,*,seed=None,options=None):self.previous=None;return super().reset(seed=seed,options=options)
 def observation(self,obs):
  height,velocity=float(obs[0]),float(obs[9])
  if self.previous is not None:
   h,v=self.previous;self.buffer.append(abs(height-h-.025*(v+velocity)))
  self.previous=(height,velocity);return obs
class GatedHeight(HeightObserver):
 def __init__(self,env,threshold):super().__init__(env,.5);self.threshold=threshold;self.flags=collections.deque(maxlen=5);self.prev=None;self.quiet=0;self.active=False
 def reset(self,*,seed=None,options=None):
  self.flags.clear();self.prev=None;self.quiet=0;self.active=False
  return super().reset(seed=seed,options=options)
 def observation(self,obs):
  h,v=float(obs[0]),float(obs[9])
  if self.prev is not None:
   ph,pv=self.prev;outlier=abs(h-ph-.025*(pv+v))>self.threshold;self.flags.append(outlier);self.quiet=0 if outlier else self.quiet+1
   if sum(self.flags)>=3:self.active=True
   elif self.quiet>=10:self.active=False
  self.prev=(h,v);filtered=super().observation(obs);return filtered if self.active else obs

def calibrate(root,group,seed):
 p=model(group,seed);policy=SAC.load(p,device='cpu');buffer=[]
 evaluate_policy_episodes(policy,lambda:Innovations(make_env('HalfCheetah-v5',seed=CALIB_START,reset_noise_scale=.1),buffer),n_episodes=CALIB_N,seed_start=CALIB_START,condition='calibration_clean',checkpoint_step=500000)
 data={'group':group,'seed':seed,'model_sha256':sha(p),'episodes':[CALIB_START,CALIB_START+CALIB_N-1],'sample_count':len(buffer),'quantile':.999,'threshold':max(.01,float(np.quantile(buffer,.999)))}
 (root/'gate_calibration').mkdir(parents=True,exist_ok=True);(root/'gate_calibration'/f'{group}-{seed}.json').write_text(json.dumps(data,indent=2)+'\n')
def prepare(root):
 cells={}
 for g in GROUPS:
  cells[g]=[]
  for s in SEEDS:
   f=root/'gate_calibration'/f'{g}-{s}.json';r=json.loads(f.read_text());h=sha(model(g,s))
   if r['model_sha256']!=h or r['seed']!=s or r['group']!=g:raise ValueError('bad calibration')
   cells[g].append({'path':str(model(g,s)),'sha256':h,'threshold':r['threshold'],'calibration_sha256':sha(f)})
 d={'models':cells,'conditions':CONDITIONS,'episodes':[START,START+N-1],'selection':'exploratory screen following height-noise diagnostic; use fresh held-out episodes for any candidate','calibration':'per-policy clean residual 99.9th percentile from 8 episodes, threshold floor .01','gate':'3 of 5 above threshold activate; 10 consecutive below threshold deactivate; .5 observer gain','implementation_sha256':sha(Path(__file__)),'observer_implementation_sha256':sha(Path(__file__).with_name('observer_screen.py'))}
 dest=root/'gate_protocol.json'
 if dest.exists():raise FileExistsError(dest)
 dest.write_text(json.dumps(d,indent=2)+'\n')
def run(root,group,seed,kind):
 p=json.loads((root/'gate_protocol.json').read_text());e=p['models'][group][seed];path=Path(e['path'])
 if sha(path)!=e['sha256']:raise ValueError('model hash')
 wrap=None if kind=='raw' else lambda env:GatedHeight(env,e['threshold'])
 evaluate.evaluate_checkpoint(root/'gate_screen',f'{group}_{kind}',seed,(path,e['sha256'],500000),episode_start=START,episode_count=N,conditions=CONDITIONS,wrap_env=wrap)
def finish(root):
 p=json.loads((root/'gate_protocol.json').read_text());out={'groups':{}}
 for g in GROUPS:
  out['groups'][g]={}
  for kind in ('raw','gate'):
   out['groups'][g][kind]={}
   for cond,(reset,noise) in CONDITIONS.items():
    cells=[]
    for seed in SEEDS:
     f=root/'gate_screen/evaluation'/f'{g}_{kind}-seed{seed}-{cond}.json';d=json.loads(f.read_text());e=p['models'][g][seed];rows=d['episodes'];spec={'condition':cond,'checkpoint_step':500000,'reset_noise_scale':reset,'base_observation_noise_std':noise,'wraps_environment':kind=='gate','wraps_policy':False}
     if d['model_sha256']!=e['sha256'] or sha(Path(e['path']))!=e['sha256'] or d['trace_sha256']!=sha(f.with_suffix('.npz')) or d['evaluation_spec']!=spec or [r['episode_seed'] for r in rows]!=list(range(START,START+N)):raise ValueError(f'bad eval {f}')
     if any(abs(r['return']-(r['forward_reward']-r['control_cost']))>1e-7 for r in rows):raise ValueError('reward')
     cells.append({'seed':seed,'return':mean(r['return'] for r in rows),'inversions':sum(r['upside_down_fraction']>.1 for r in rows)})
    out['groups'][g][kind][cond]={'mean_return':mean(c['return'] for c in cells),'seed_sd':stdev(c['return'] for c in cells),'inversions':sum(c['inversions'] for c in cells),'per_seed':cells}
 (root/'gate_screen/summary.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('command',choices=('calibrate','prepare','evaluate','summarize'));p.add_argument('root',type=Path);p.add_argument('--group',choices=GROUPS);p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--kind',choices=('raw','gate'));a=p.parse_args()
 if a.command=='calibrate':calibrate(a.root,a.group,a.seed)
 elif a.command=='prepare':prepare(a.root)
 elif a.command=='evaluate':run(a.root,a.group,a.seed,a.kind)
 else:finish(a.root)
