"""Observational stress test using oracle-clean channels with shared noise draws."""
import argparse,hashlib,json
from pathlib import Path
from statistics import mean
import numpy as np
from stable_baselines3 import SAC
from baseline.baseline_core import GaussianObservationNoise,make_env,evaluate_policy_episodes
GROUPS=('smooth_control','smooth_pitch');MODES=('full','except_height','except_pitch','except_both','clean');SEEDS=range(5);START=651000;N=30
SOURCE=Path('/mnt/data/kaigeliang/half_cheetah_pitch_independent_20261123/from_scratch')
class MaskedNoise(GaussianObservationNoise):
 def __init__(self,env,std,mode):super().__init__(env,std);self.mode=mode
 def observation(self,observation):
  clean=np.asarray(observation);noisy=super().observation(observation)
  if self.mode in ('except_height','except_both'):noisy[0]=clean[0]
  if self.mode in ('except_pitch','except_both'):noisy[1]=clean[1]
  if self.mode=='clean':noisy[:]=clean
  return noisy

def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def model(group,seed):return SOURCE/'results'/group/f'seed_{seed}'/f'from-scratch-seed-{seed}'/'models/final_model.zip'
def prepare(root):
 models={g:[{'path':str(model(g,s)),'sha256':sha(model(g,s))} for s in SEEDS] for g in GROUPS}
 d={'purpose':'fixed-policy channel-noise masking diagnosis, not a deployable filter or training intervention','groups':GROUPS,'seeds':list(SEEDS),'noise_std':[.05,.1],'modes':MODES,'episode_range':[START,START+N-1],'models':models,'masking':'observation index 0 is height, index 1 torso pitch; noise RNG consumes all coordinates before masking','implementation_sha256':sha(Path(__file__))}
 path=root/'noise_mask_protocol.json'
 if path.exists():raise FileExistsError(path)
 path.write_text(json.dumps(d,indent=2)+'\n')
def run(root,group,seed):
 p=json.loads((root/'noise_mask_protocol.json').read_text());path=model(group,seed);h=sha(path)
 if h!=p['models'][group][seed]['sha256']:raise ValueError('model mismatch')
 policy=SAC.load(path,device='cpu');cells=[]
 for std in (.05,.1):
  for mode in MODES:
   def factory():
    env=make_env('HalfCheetah-v5',seed=START,reset_noise_scale=.1)
    assert env.unwrapped.model.joint('rootz').qposadr[0]==1 and env.unwrapped.model.joint('rooty').qposadr[0]==2
    return MaskedNoise(env,std,mode)
   eps,_=evaluate_policy_episodes(policy,factory,n_episodes=N,seed_start=START,condition=mode,checkpoint_step=500000)
   assert [x['episode_seed'] for x in eps]==list(range(START,START+N))
   cells.append({'std':std,'mode':mode,'mean_return':mean(x['return'] for x in eps),'inversions':sum(x['upside_down_fraction']>.1 for x in eps),'episode_records':eps})
 d={'group':group,'training_seed':seed,'model_sha256':h,'cells':cells};out=root/'noise_masks';out.mkdir(parents=True,exist_ok=True);(out/f'{group}-seed{seed}.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def finish(root):
 proto=json.loads((root/'noise_mask_protocol.json').read_text());rows=[]
 for g in GROUPS:
  for s in SEEDS:
   d=json.loads((root/'noise_masks'/f'{g}-seed{s}.json').read_text())
   if d['model_sha256']!=proto['models'][g][s]['sha256']:raise ValueError('model mismatch')
   rows.append(d)
 out={'protocol':proto,'seed_results':rows};(root/'noise_masks'/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('command',choices=('prepare','evaluate','summarize'));p.add_argument('root',type=Path);p.add_argument('--group',choices=GROUPS);p.add_argument('--seed',type=int,choices=SEEDS);a=p.parse_args()
 if a.command=='prepare':prepare(a.root)
 elif a.command=='evaluate':run(a.root,a.group,a.seed)
 else:finish(a.root)
