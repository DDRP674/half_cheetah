"""Fresh-episode follow-up for the clean-calibrated gated height observer."""
import argparse,hashlib,json
from pathlib import Path
from statistics import mean,stdev
import evaluate
from gated_observer import GatedHeight
GROUPS=('smooth_control','smooth_pitch');SEEDS=range(5);CONDITIONS={'clean':(.1,0.),'reset_02':(.2,0.),'obs_005':(.1,.05),'obs_010':(.1,.10)};START=652400;N=60
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def prepare(root):
 prior=root/'gate_protocol.json';screen=root/'gate_screen/summary.json';p=json.loads(prior.read_text());d={'models':p['models'],'source_gate_protocol_sha256':sha(prior),'screen_summary_sha256':sha(screen),'conditions':CONDITIONS,'episode_range':[START,START+N-1],'selection':'post-hoc gate selected after exploratory screen; independent episode draws, same previously studied trained policies','implementation_sha256':sha(Path(__file__))}
 target=root/'gate_followup_protocol.json'
 if target.exists():raise FileExistsError(target)
 target.write_text(json.dumps(d,indent=2)+'\n')
def run(root,group,seed,kind):
 p=json.loads((root/'gate_followup_protocol.json').read_text());e=p['models'][group][seed];path=Path(e['path'])
 if sha(path)!=e['sha256']:raise ValueError('model mismatch')
 wrap=None if kind=='raw' else lambda env:GatedHeight(env,e['threshold'])
 evaluate.evaluate_checkpoint(root/'gate_followup',f'{group}_{kind}',seed,(path,e['sha256'],500000),episode_start=START,episode_count=N,conditions=CONDITIONS,wrap_env=wrap)
def finish(root):
 p=json.loads((root/'gate_followup_protocol.json').read_text());out={'groups':{}}
 for g in GROUPS:
  out['groups'][g]={}
  for kind in ('raw','gate'):
   out['groups'][g][kind]={}
   for cond,(reset,noise) in CONDITIONS.items():
    cells=[]
    for seed in SEEDS:
     f=root/'gate_followup/evaluation'/f'{g}_{kind}-seed{seed}-{cond}.json';d=json.loads(f.read_text());rows=d['episodes'];e=p['models'][g][seed];spec={'condition':cond,'checkpoint_step':500000,'reset_noise_scale':reset,'base_observation_noise_std':noise,'wraps_environment':kind=='gate','wraps_policy':False}
     if d['model_sha256']!=e['sha256'] or sha(Path(e['path']))!=e['sha256'] or d['trace_sha256']!=sha(f.with_suffix('.npz')) or d['evaluation_spec']!=spec or [x['episode_seed'] for x in rows]!=list(range(START,START+N)):raise ValueError(f'bad evaluation {f}')
     if any(abs(x['return']-(x['forward_reward']-x['control_cost']))>1e-7 for x in rows):raise ValueError('reward mismatch')
     cells.append({'seed':seed,'return':mean(x['return'] for x in rows),'inversions':sum(x['upside_down_fraction']>.1 for x in rows)})
    out['groups'][g][kind][cond]={'mean_return':mean(x['return'] for x in cells),'seed_sd':stdev(x['return'] for x in cells),'inversions':sum(x['inversions'] for x in cells),'per_seed':cells}
 (root/'gate_followup/summary.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('command',choices=('prepare','evaluate','summarize'));p.add_argument('root',type=Path);p.add_argument('--group',choices=GROUPS);p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--kind',choices=('raw','gate'));a=p.parse_args()
 if a.command=='prepare':prepare(a.root)
 elif a.command=='evaluate':run(a.root,a.group,a.seed,a.kind)
 else:finish(a.root)
