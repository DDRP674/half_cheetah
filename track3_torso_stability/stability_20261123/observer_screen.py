"""Causal, observation-only height-observer screen on frozen scratch policies."""
import argparse,hashlib,json
from pathlib import Path
from statistics import mean,stdev
import gymnasium as gym
import evaluate

SEEDS=range(5);GROUPS=('smooth_control','smooth_pitch');GAINS={'raw':None,'gain020':.2,'gain050':.5,'gain080':.8}
CONDITIONS={'clean':(.1,0.),'obs_005':(.1,.05),'obs_010':(.1,.10)};START=652000;N=30
SOURCE=Path('/mnt/data/kaigeliang/half_cheetah_pitch_independent_20261123/from_scratch')
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def model(g,s):return SOURCE/'results'/g/f'seed_{s}'/f'from-scratch-seed-{s}'/'models/final_model.zip'
class HeightObserver(gym.ObservationWrapper):
 def __init__(self,env,gain):
  super().__init__(env);self.gain=gain;self.height=None;self.velocity=None
  if self.observation_space.shape!=(17,) or abs(self.unwrapped.dt-.05)>1e-12:raise ValueError('unexpected layout')
 def reset(self,*,seed=None,options=None):
  self.height=None;self.velocity=None;return super().reset(seed=seed,options=options)
 def observation(self,observation):
  z=float(observation[0]);v=float(observation[9])
  if self.height is None:self.height=z
  else:
   predicted=self.height+.025*(self.velocity+v);self.height=predicted+self.gain*(z-predicted)
  self.velocity=v;out=observation.copy();out[0]=self.height;return out

def prepare(root):
 models={g:[{'path':str(model(g,s)),'sha256':sha(model(g,s))} for s in SEEDS] for g in GROUPS}
 p={'models':models,'groups':GROUPS,'gains':GAINS,'episode_range':[START,START+N-1],'conditions':CONDITIONS,'description':'causal height estimate from noisy observations and velocity; no privileged simulator state used for filtering','selection':'exploratory screen on five previously observed policies; preserve >=98% mean clean return, and improve mean return at both noise levels without more prolonged inversions at either; report all gains regardless','implementation_sha256':sha(Path(__file__))}
 dest=root/'observer_protocol.json'
 if dest.exists():raise FileExistsError(dest)
 dest.write_text(json.dumps(p,indent=2)+'\n')
def run(root,group,seed,kind):
 protocol=json.loads((root/'observer_protocol.json').read_text());info=protocol['models'][group][seed];path=Path(info['path'])
 if sha(path)!=info['sha256']:raise ValueError('checkpoint mismatch')
 gain=GAINS[kind];wrap=None if gain is None else (lambda env:HeightObserver(env,gain))
 evaluate.evaluate_checkpoint(root/'observer_screen',f'{group}_{kind}',seed,(path,info['sha256'],500000),episode_start=START,episode_count=N,conditions=CONDITIONS,wrap_env=wrap)
def summarize(root):
 protocol=json.loads((root/'observer_protocol.json').read_text());out={'groups':{}}
 for group in GROUPS:
  out['groups'][group]={}
  for kind in GAINS:
   out['groups'][group][kind]={}
   for cond in CONDITIONS:
    cells=[]
    for seed in SEEDS:
     f=root/'observer_screen/evaluation'/f'{group}_{kind}-seed{seed}-{cond}.json';r=json.loads(f.read_text());rows=r['episodes']; info=protocol['models'][group][seed]
     exp={'condition':cond,'checkpoint_step':500000,'reset_noise_scale':CONDITIONS[cond][0],'base_observation_noise_std':CONDITIONS[cond][1],'wraps_environment':kind!='raw','wraps_policy':False}
     if r['model_sha256']!=info['sha256'] or r['evaluation_spec']!=exp or r['trace_sha256']!=sha(f.with_suffix('.npz')) or [x['episode_seed'] for x in rows]!=list(range(START,START+N)):raise ValueError(f'bad evaluation {f}')
     if any(abs(x['return']-(x['forward_reward']-x['control_cost']))>1e-7 for x in rows):raise ValueError('reward decomposition')
     cells.append({'seed':seed,'return':mean(x['return'] for x in rows),'inversions':sum(x['upside_down_fraction']>.1 for x in rows)})
    out['groups'][group][kind][cond]={'mean_return':mean(x['return'] for x in cells),'seed_sd':stdev(x['return'] for x in cells),'inversions':sum(x['inversions'] for x in cells),'per_seed':cells}
 path=root/'observer_screen/summary.json';path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('command',choices=('prepare','evaluate','summarize'));p.add_argument('root',type=Path);p.add_argument('--group',choices=GROUPS);p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--kind',choices=GAINS);a=p.parse_args()
 if a.command=='prepare':prepare(a.root)
 elif a.command=='evaluate':run(a.root,a.group,a.seed,a.kind)
 else:summarize(a.root)
