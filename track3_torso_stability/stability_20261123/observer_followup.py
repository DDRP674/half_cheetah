"""Fresh-episode follow-up of screen-selected causal height observers."""
import argparse,hashlib,json
from pathlib import Path
from statistics import mean,stdev
import evaluate
from observer_screen import HeightObserver
GROUPS=('smooth_control','smooth_pitch');GAINS={'raw':None,'gain050':.5,'gain080':.8};SEEDS=range(5)
CONDITIONS={'clean':(.1,0.),'reset_02':(.2,0.),'obs_005':(.1,.05),'obs_010':(.1,.10)};START=652100;N=60

def sha(path):
 with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def prepare(root):
 previous=json.loads((root/'observer_protocol.json').read_text());screen=json.loads((root/'observer_screen/summary.json').read_text())
 raw=screen['groups']['smooth_pitch']['raw'];candidate=screen['groups']['smooth_pitch']['gain050']
 if not (candidate['clean']['mean_return'] >= .98*raw['clean']['mean_return'] and all(candidate[c]['mean_return']>raw[c]['mean_return'] and candidate[c]['inversions']<=raw[c]['inversions'] for c in ('obs_005','obs_010'))):raise ValueError('Selected gain does not satisfy screen criterion')
 d={'models':previous['models'],'screen_protocol_sha256':sha(root/'observer_protocol.json'),'screen_summary_sha256':sha(root/'observer_screen/summary.json'),'episode_range':[START,START+N-1],'conditions':CONDITIONS,'groups':GROUPS,'gains':GAINS,'selection':'gain .5 selected for pitch policies after observing screen; .8 and smooth control included for sensitivity. New episode draws, not new trained policies.','implementation_sha256':sha(Path(__file__))}
 dest=root/'observer_followup_protocol.json'
 if dest.exists():raise FileExistsError(dest)
 dest.write_text(json.dumps(d,indent=2)+'\n')
def run(root,group,seed,kind):
 p=json.loads((root/'observer_followup_protocol.json').read_text());entry=p['models'][group][seed];path=Path(entry['path'])
 if sha(path)!=entry['sha256']:raise ValueError('model mismatch')
 gain=GAINS[kind];wrap=None if gain is None else lambda env:HeightObserver(env,gain)
 evaluate.evaluate_checkpoint(root/'observer_followup',f'{group}_{kind}',seed,(path,entry['sha256'],500000),episode_start=START,episode_count=N,conditions=CONDITIONS,wrap_env=wrap)
def summarize(root):
 p=json.loads((root/'observer_followup_protocol.json').read_text());out={'groups':{}}
 for group in GROUPS:
  out['groups'][group]={}
  for kind in GAINS:
   out['groups'][group][kind]={}
   for cond,(reset,noise) in CONDITIONS.items():
    cells=[]
    for seed in SEEDS:
     f=root/'observer_followup/evaluation'/f'{group}_{kind}-seed{seed}-{cond}.json';d=json.loads(f.read_text());rows=d['episodes'];entry=p['models'][group][seed]
     exp={'condition':cond,'checkpoint_step':500000,'reset_noise_scale':reset,'base_observation_noise_std':noise,'wraps_environment':kind!='raw','wraps_policy':False}
     if d['model_sha256']!=entry['sha256'] or sha(Path(entry['path']))!=entry['sha256'] or d['evaluation_spec']!=exp or d['trace_sha256']!=sha(f.with_suffix('.npz')) or [r['episode_seed'] for r in rows]!=list(range(START,START+N)):raise ValueError('bad evaluation')
     if any(abs(r['return']-(r['forward_reward']-r['control_cost']))>1e-7 for r in rows):raise ValueError('bad reward')
     cells.append({'seed':seed,'return':mean(x['return'] for x in rows),'inversions':sum(x['upside_down_fraction']>.1 for x in rows)})
    out['groups'][group][kind][cond]={'mean_return':mean(x['return'] for x in cells),'seed_sd':stdev(x['return'] for x in cells),'inversions':sum(x['inversions'] for x in cells),'per_seed':cells}
 (root/'observer_followup/summary.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('command',choices=('prepare','evaluate','summarize'));p.add_argument('root',type=Path);p.add_argument('--group',choices=GROUPS);p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--kind',choices=GAINS);a=p.parse_args()
 if a.command=='prepare':prepare(a.root)
 elif a.command=='evaluate':run(a.root,a.group,a.seed,a.kind)
 else:summarize(a.root)
