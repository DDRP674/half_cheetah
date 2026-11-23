"""Fresh paired-noise follow-up to a discovered 25k stress-test disparity."""
import argparse,hashlib,json
from pathlib import Path
from statistics import mean,stdev
import evaluate,study
SEEDS=range(5); ARMS=('control','pitch_rate_only'); STUDIES=('confirm25','long50')
START=631000;N=120; CONDITIONS={'obs_005':(.1,.05),'obs_010':(.1,.10)}
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def prepare(root):
 models={}
 for st in STUDIES:
  models[st]={}
  for arm in ARMS:
   models[st][arm]=[{'path':str(study.path_for(root,s,arm,st).resolve()),'sha256':sha(study.path_for(root,s,arm,st))} for s in SEEDS]
 data={'purpose':'fresh episode follow-up after observing 25k stress-test disparity; not a new training-seed replication','episode_range':[START,START+N-1],'conditions':CONDITIONS,'models':models,'arms':ARMS,'seeds':list(SEEDS),'selection':'all five seeds and all four treatment/budget cells retained regardless of outcome','primary_observation':'at sigma .10 compare seed-level inversion counts in 25k control vs pitch; report 50k and sigma .05 separately','noise_seed_pairing':'shared across policies within each seed'}
 p=root/'noise_holdout_protocol.json'
 if p.exists():raise FileExistsError(p)
 p.write_text(json.dumps(data,indent=2)+'\n')
def worker(root,st,seed,arm):
 protocol=json.loads((root/'noise_holdout_protocol.json').read_text());entry=protocol['models'][st][arm][seed];path=Path(entry['path'])
 if sha(path)!=entry['sha256']:raise ValueError('model mismatch')
 evaluate.evaluate_checkpoint(root/'noise_holdout'/st,arm,seed,(path,entry['sha256'],525000 if st=='confirm25' else 550000),episode_start=START,episode_count=N,conditions=CONDITIONS)
def finish(root):
 proto=json.loads((root/'noise_holdout_protocol.json').read_text());out={'episode_range':[START,START+N-1],'studies':{}}
 for st in STUDIES:
  cells=[]
  for seed in SEEDS:
   cell={'seed':seed,'conditions':{}}
   for cond in CONDITIONS:
    results={};episode_rows={}
    for arm in ARMS:
     path=root/'noise_holdout'/st/'evaluation'/f'{arm}-seed{seed}-{cond}.json';d=json.loads(path.read_text());z=path.with_suffix('.npz');rows=d['episodes'];expect=proto['models'][st][arm][seed]
     if d['model_sha256']!=expect['sha256'] or sha(Path(expect['path']))!=expect['sha256'] or d['trace_sha256']!=sha(z) or [r['episode_seed'] for r in rows]!=list(range(START,START+N)):raise ValueError('inconsistent eval')
     if any(abs(r['return']-(r['forward_reward']-r['control_cost']))>1e-7 for r in rows):raise ValueError('reward mismatch')
     results[arm]={'return':mean(r['return'] for r in rows),'inversions':sum(r['upside_down_fraction']>.1 for r in rows)};episode_rows[arm]=rows
    a,b=episode_rows.values();results['paired_control_only']=sum(x['upside_down_fraction']>.1 and y['upside_down_fraction']<=.1 for x,y in zip(a,b));results['paired_pitch_only']=sum(x['upside_down_fraction']<=.1 and y['upside_down_fraction']>.1 for x,y in zip(a,b));cell['conditions'][cond]=results
   cells.append(cell)
  out['studies'][st]={'seeds':cells,'aggregate':{cond:{arm:{'inversions':sum(r['conditions'][cond][arm]['inversions'] for r in cells),'return_mean':mean(r['conditions'][cond][arm]['return'] for r in cells),'return_seed_sd':stdev(r['conditions'][cond][arm]['return'] for r in cells)} for arm in ARMS} for cond in CONDITIONS}}
 p=root/'noise_holdout/noise_holdout_summary.json';p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({s:d['aggregate'] for s,d in out['studies'].items()},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('command',choices=('prepare','evaluate','summarize'));p.add_argument('root',type=Path);p.add_argument('--study',choices=STUDIES);p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--arm',choices=ARMS);a=p.parse_args()
 if a.command=='prepare':prepare(a.root)
 elif a.command=='evaluate':worker(a.root,a.study,a.seed,a.arm)
 else:finish(a.root)
