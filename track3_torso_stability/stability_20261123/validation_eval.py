"""Evaluate only the frozen development selections on unseen training seeds."""
import argparse, hashlib, json
from pathlib import Path
from statistics import mean, stdev
import evaluate
from factorial import ARMS, CONDITIONS
SEEDS=(5,6,7); START=653000; N=60

def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def selected(root):
 p=json.loads((root/'validation_protocol.json').read_text()); s=json.loads((root/'selection.json').read_text())
 if s['protocol_sha256']!=sha(root/'validation_protocol.json') or s['development_summary_sha256']!=sha(root/'factorial_summary.json'):raise ValueError('selection inputs changed')
 arms=set()
 for block in s['selection'].values():
  if block['candidate'] is not None:arms.update((block['control'],block['candidate']))
 return p, sorted(arms)
def model(root,arm,seed):
 return root/'validation/results'/arm/f'seed_{seed}'/f'factorial-seed-{seed}'/'models/final_model.zip'
def evaluate_one(root,arm,seed):
 p,arms=selected(root)
 if arm not in arms:raise ValueError('arm not selected')
 path=model(root,arm,seed);h=sha(path);rec=json.loads((path.parent.parent/'variant_receipt.json').read_text());u,n,pr=ARMS[arm]
 expected={'seed':seed,'arm':arm,'steps':500000,'upright_weight':u,'training_observation_noise_std':n,'pitch_rate_weight':pr,'pitch_rate_cap':4.,'action_smoothness_weight':.3,'model_sha256':h,'implementation_sha256':p['source_sha256']['variant_train.py']}
 if any(rec[k]!=v for k,v in expected.items()):raise ValueError('validation receipt mismatch')
 evaluate.evaluate_checkpoint(root/'validation_test',arm,seed,(path,h,500000),episode_start=START,episode_count=N,conditions=CONDITIONS)
def summarize(root):
 p,arms=selected(root);out={'selection_sha256':sha(root/'selection.json'),'episode_range':[START,START+N-1],'arms':{}}
 for arm in arms:
  out['arms'][arm]={}
  for cond,(reset,noise) in CONDITIONS.items():
   cells=[]
   for seed in SEEDS:
    path=model(root,arm,seed);f=root/'validation_test/evaluation'/f'{arm}-seed{seed}-{cond}.json';d=json.loads(f.read_text());r=d['episodes']
    spec={'condition':cond,'checkpoint_step':500000,'reset_noise_scale':reset,'base_observation_noise_std':noise,'wraps_environment':False,'wraps_policy':False}
    if d['evaluation_spec']!=spec or d['model_sha256']!=sha(path) or d['trace_sha256']!=sha(f.with_suffix('.npz')) or [x['episode_seed'] for x in r]!=list(range(START,START+N)):raise ValueError(f'bad evaluation {f}')
    if any(abs(x['return']-(x['forward_reward']-x['control_cost']))>1e-7 for x in r):raise ValueError('reward mismatch')
    cells.append({'seed':seed,'mean_return':mean(x['return'] for x in r),'inversions':sum(x['upside_down_fraction']>.1 for x in r),'model_sha256':sha(path)})
   out['arms'][arm][cond]={'mean_return':mean(x['mean_return'] for x in cells),'seed_sd':stdev(x['mean_return'] for x in cells),'inversions':sum(x['inversions'] for x in cells),'per_seed':cells}
 path=root/'validation_test/summary.json';path.parent.mkdir(exist_ok=True);path.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('command',choices=('arms','evaluate','summarize'));p.add_argument('root',type=Path);p.add_argument('--arm');p.add_argument('--seed',type=int,choices=SEEDS);a=p.parse_args()
 if a.command=='arms':print(' '.join(selected(a.root)[1]))
 elif a.command=='evaluate':evaluate_one(a.root,a.arm,a.seed)
 else:summarize(a.root)
