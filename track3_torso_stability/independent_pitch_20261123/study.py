"""Sealed independent-seed test and longer same-parent SAC continuations."""
import argparse, hashlib, json, sys
from pathlib import Path
from statistics import mean, stdev
import numpy as np
import evaluate
from trajectory_metrics import upright_samples, wrapped_pitch, match_speed

SEEDS=range(5)
ARMS=('control','pitch_rate_only')
CONDITIONS={'clean':(.1,0.),'reset_02':(.2,0.),'obs_005':(.1,.05),'obs_010':(.1,.10)}
EPISODES={'confirm25':630000,'long50':630100}
N=60

def sha(path):
 with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def path_for(root, seed, arm, study):
 if arm=='parent': return root/'reference/results/smooth_0p3'/f'seed_{seed}'/f'main-rerun-seed-{seed}'/'models/final_model.zip'
 if study=='confirm25' and seed<3:
  return Path('/mnt/data/kaigeliang/half_cheetah_primary_parent_20261120_bVsUv6/training')/arm/f'seed_{seed}'/'final_model.zip'
 return root/('confirm25' if study=='confirm25' else 'long50')/'training'/arm/f'seed_{seed}'/'final_model.zip'

def prepare(root):
 parents=[]
 for seed in SEEDS:
  path=path_for(root,seed,'parent','confirm25'); run=path.parent.parent
  receipt_path=(Path('/mnt/data/kaigeliang/half_cheetah_main_rerun_20261117/analysis/unified_final_noise_20261119') if seed<3 else Path('/mnt/data/kaigeliang/half_cheetah_extension_20261122/analysis/primary'))/f'smooth_0p3-seed{seed}_clean_receipt.json'
  receipt=json.loads(receipt_path.read_text()); modelsha=sha(path)
  if receipt['model_sha256']!=modelsha:raise ValueError(f'parent mismatch: {seed}')
  parents.append({'seed':seed,'model':str(path.resolve()),'model_sha256':modelsha,
    'replay_sha256':sha(path.with_name('final_replay_buffer.pkl')),'config_sha256':sha(run/'config.json'),'evaluation_receipt_sha256':sha(receipt_path)})
 protocol={'purpose':'independent held-out seeds 3–4 at 25k; exploratory 50k continuation on all five','parents':parents,
 'arms':{'control':[0.,0.], 'pitch_rate_only':[.1,0.]},'pitch_rate_cap_rad_s':4.,'replay_history':75000,
 'learning_rate':.0001,'interaction_seed':'61000 + training_seed','training_steps':{'confirm25':25000,'long50':50000},
 'evaluation':{'episodes_per_seed_and_condition':N,'episode_start':EPISODES,'conditions':CONDITIONS,
 'metrics':['original return','velocity','long inversion >10% frames','matched pitch p90','matched pitch change'],
 'pitch_match':'upright |pitch| <=45 deg, speed >=1m/s after 5s; balance 0.5m/s bins within paired episodes'},
 'interpretation':'25k seeds 3–4 are independent follow-up; 50k and fresh episodes for original seeds are exploratory; 60 episodes per policy do not represent 60 training seeds',
 'code_sha256':{p.name:sha(p) for p in [Path(__file__),Path(evaluate.__file__),Path(__file__).with_name('train.py'),Path(__file__).with_name('trajectory_metrics.py')]}}
 target=root/'protocol.json'
 if target.exists(): raise FileExistsError(target)
 target.write_text(json.dumps(protocol,indent=2)+'\n')

def evaluate_one(root,study,seed,arm):
 protocol=json.loads((root/'protocol.json').read_text())
 for p in protocol['parents']:
  if sha(path_for(root,p['seed'],'parent',study))!=p['model_sha256']:raise ValueError('parent changed')
 path=path_for(root,seed,arm,study);digest=sha(path)
 if arm!='parent':
  receipt=json.loads(path.with_name('completion.json').read_text())
  expected=25000 if study=='confirm25' else 50000
  if any([receipt['training_seed']!=seed,receipt['method']!=arm,receipt['fine_tune_steps']!=expected,
          receipt['parent_model_sha256']!=protocol['parents'][seed]['model_sha256'],receipt['model_sha256']!=digest]):raise ValueError('training provenance mismatch')
 step=500000 if arm=='parent' else 525000 if study=='confirm25' else 550000
 evaluate.evaluate_checkpoint(root/study,arm,seed,(path,digest,step),episode_start=EPISODES[study],episode_count=N,conditions=CONDITIONS)

def finish(root,study):
 protocol=json.loads((root/'protocol.json').read_text()); output=root/study
 groups=('parent',*ARMS) if study=='confirm25' else ARMS
 report={'study':study,'episodes':[EPISODES[study],EPISODES[study]+N-1],'seed_summaries':[],'conditions':CONDITIONS}
 for seed in SEEDS:
  cell={'training_seed':seed,'results':{},'matched':{}}
  for cond in CONDITIONS:
   traces={}
   for group in groups:
    path=output/'evaluation'/f'{group}-seed{seed}-{cond}.json';d=json.loads(path.read_text());npz=path.with_suffix('.npz')
    if d['model_sha256']!=sha(path_for(root,seed,group,study)) or d['trace_sha256']!=sha(npz):raise ValueError(f'hash mismatch {path}')
    rows=d['episodes'];assert [r['episode_seed'] for r in rows]==list(range(EPISODES[study],EPISODES[study]+N))
    if any(abs(r['return']-(r['forward_reward']-r['control_cost']))>1e-7 for r in rows):raise ValueError('reward mismatch')
    cell['results'].setdefault(group,{})[cond]={'mean_return':mean(x['return'] for x in rows),'mean_speed':mean(x['mean_x_velocity'] for x in rows),'inversions':sum(x['upside_down_fraction']>.1 for x in rows)}
    with np.load(npz) as data: arr=data['traces']
    traces[group]=upright_samples(arr,wrapped_pitch(arr),45,1,100)
   cell['matched'][cond]=match_speed(traces['control'],traces['pitch_rate_only'])
  report['seed_summaries'].append(cell)
 report['aggregate']={}
 for cond in CONDITIONS:
  entry={}
  for g in groups:
   rows=[r['results'][g][cond] for r in report['seed_summaries']]
   entry[g]={'return_mean':mean(r['mean_return'] for r in rows),'return_seed_sd':stdev(r['mean_return'] for r in rows),'speed_mean':mean(r['mean_speed'] for r in rows),'inversions':sum(r['inversions'] for r in rows)}
  report['aggregate'][cond]=entry
 (output/'study_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
 print(json.dumps(report['aggregate'],indent=2),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('command',choices=('prepare','evaluate','summarize'));p.add_argument('root',type=Path);p.add_argument('--study',choices=EPISODES);p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--arm',choices=('parent',*ARMS));a=p.parse_args()
 if a.command=='prepare':prepare(a.root)
 elif a.command=='evaluate':evaluate_one(a.root,a.study,a.seed,a.arm)
 else:finish(a.root,a.study)
