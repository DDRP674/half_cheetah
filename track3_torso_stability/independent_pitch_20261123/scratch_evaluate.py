"""Evaluate pre-specified from-scratch SAC comparisons on fresh episodes."""
import argparse,hashlib,json
from pathlib import Path
from statistics import mean,stdev
import numpy as np
import evaluate
from trajectory_metrics import upright_samples,wrapped_pitch,match_speed
GROUPS=('smooth_control','smooth_pitch');SEEDS=range(5)
START=640000;N=60
CONDITIONS={'clean':(.1,0.),'reset_02':(.2,0.),'obs_005':(.1,.05),'obs_010':(.1,.10)}
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def model(root,group,seed):return root/'from_scratch/results'/group/f'seed_{seed}'/f'from-scratch-seed-{seed}'/'models/final_model.zip'
def prepare(root):
 files=['from_scratch.py','scratch_evaluate.py','train.py','evaluate.py','trajectory_metrics.py','test_scratch_reward.py']
 protocol={'seeds':list(SEEDS),'arms':GROUPS,'environment_steps_per_seed':500000,'device':'cpu','action_change_weight':.3,'pitch_rate_weights':[0,.1], 'pitch_rate_cap_rad_s':4.,'eval_episode_range':[START,START+N-1],'conditions':CONDITIONS,'eval_original_reward':True,'code_sha256':{p:sha(Path(__file__).with_name(p)) for p in files},'interpretation':'Seeds 3–4 were not used to choose pitch weight; 0–2 are development seeds. Noise episodes are repeated observations within each trained policy.'}
 target=root/'scratch_protocol.json'
 if target.exists():raise FileExistsError(target)
 target.write_text(json.dumps(protocol,indent=2)+'\n')
def eval_one(root,seed,group):
 path=model(root,group,seed); digest=sha(path); run=path.parent.parent
 d=json.loads((run/'pitch_study_receipt.json').read_text()); protocol=json.loads((root/'scratch_protocol.json').read_text())
 expected={'seed':seed,'arm':group,'training_steps':500000,'model_sha256':digest,'pitch_rate_weight':0. if group==GROUPS[0] else .1,'training_device':'cpu'}
 if any(d[k]!=v for k,v in expected.items()) or d['implementation_sha256']!=protocol['code_sha256']['from_scratch.py']:raise ValueError('training receipt mismatch')
 evaluate.evaluate_checkpoint(root/'from_scratch',group,seed,(path,digest,500000),episode_start=START,episode_count=N,conditions=CONDITIONS)
def summarize(root):
 output=root/'from_scratch';report={'episode_range':[START,START+N-1],'conditions':CONDITIONS,'seed_summaries':[]}
 for seed in SEEDS:
  cell={'training_seed':seed,'results':{},'matched':{}}
  for cond in CONDITIONS:
   traces={}
   for g in GROUPS:
    f=output/'evaluation'/f'{g}-seed{seed}-{cond}.json';r=json.loads(f.read_text());z=f.with_suffix('.npz'); rows=r['episodes']
    if r['model_sha256']!=sha(model(root,g,seed)) or r['trace_sha256']!=sha(z) or [x['episode_seed'] for x in rows]!=list(range(START,START+N)):raise ValueError(f'hash/episode mismatch {f}')
    if any(abs(x['return']-(x['forward_reward']-x['control_cost']))>1e-7 for x in rows):raise ValueError('reward mismatch')
    cell['results'].setdefault(g,{})[cond]={'mean_return':mean(x['return'] for x in rows),'mean_speed':mean(x['mean_x_velocity'] for x in rows),'inversions':sum(x['upside_down_fraction']>.1 for x in rows)}
    with np.load(z) as data: arr=data['traces']
    traces[g]=upright_samples(arr,wrapped_pitch(arr),45,1,100)
   cell['matched'][cond]=match_speed(traces[GROUPS[0]],traces[GROUPS[1]])
  report['seed_summaries'].append(cell)
 report['aggregate']={}
 for cond in CONDITIONS:
  report['aggregate'][cond]={}
  for g in GROUPS:
   rows=[x['results'][g][cond] for x in report['seed_summaries']]
   report['aggregate'][cond][g]={'return_mean':mean(x['mean_return'] for x in rows),'return_seed_sd':stdev(x['mean_return'] for x in rows),'speed_mean':mean(x['mean_speed'] for x in rows),'inversions':sum(x['inversions'] for x in rows)}
 (output/'scratch_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
 print(json.dumps(report['aggregate'],indent=2),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('command',choices=('prepare','evaluate','summarize'));p.add_argument('root',type=Path);p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--arm',choices=GROUPS);a=p.parse_args()
 if a.command=='prepare':prepare(a.root)
 elif a.command=='evaluate':eval_one(a.root,a.seed,a.arm)
 else:summarize(a.root)
