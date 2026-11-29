"""Independently audit continuation provenance and recorded evaluation conditions."""
import argparse,hashlib,json
from pathlib import Path

def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('study',choices=('confirm25','long50'));a=p.parse_args()
protocol=json.loads((a.root/'protocol.json').read_text()); start=630000 if a.study=='confirm25' else 630100;step=525000 if a.study=='confirm25' else 550000
arms=('parent','control','pitch_rate_only') if a.study=='confirm25' else ('control','pitch_rate_only');verified=0
for seed in range(5):
 for arm in arms:
  if arm=='parent': model=Path(protocol['parents'][seed]['model'])
  elif a.study=='confirm25' and seed<3: model=Path('/mnt/data/kaigeliang/half_cheetah_primary_parent_20261120_bVsUv6/training')/arm/f'seed_{seed}'/'final_model.zip'
  else:model=a.root/a.study/'training'/arm/f'seed_{seed}'/'final_model.zip'
  h=sha(model)
  if arm!='parent':
   r=json.loads(model.with_name('completion.json').read_text()); expected={'training_seed':seed,'interaction_seed':61000+seed,'parent_group':'smooth_0p3','method':arm,'parent_start_step':500000,'fine_tune_steps':step-500000,'learning_rate':.0001,'replay_history_steps':75000,'pitch_rate_cost':.1 if arm=='pitch_rate_only' else 0.,'extra_inversion_cost':0.,'pitch_rate_cap_rad_s':4.,'parent_model_sha256':protocol['parents'][seed]['model_sha256'],'model_sha256':h}
   for k,v in expected.items():
    if r[k]!=v:raise ValueError(f'provenance mismatch {seed} {arm} {k}: {r[k]} vs {v}')
  for cond,(reset,noise) in protocol['evaluation']['conditions'].items():
   f=a.root/a.study/'evaluation'/f'{arm}-seed{seed}-{cond}.json';d=json.loads(f.read_text());z=f.with_suffix('.npz')
   spec={'condition':cond,'checkpoint_step':500000 if arm=='parent' else step,'reset_noise_scale':reset,'base_observation_noise_std':noise,'wraps_environment':False,'wraps_policy':False}
   if d['evaluation_spec']!=spec or d['model_sha256']!=h or d['trace_sha256']!=sha(z):raise ValueError(f'evaluation mismatch {f}')
   if [x['episode_seed'] for x in d['episodes']]!=list(range(start,start+60)):raise ValueError(f'episode mismatch {f}')
   verified+=len(d['episodes'])
print(f'{a.study}: audited {verified} episode records, condition specs, training receipts, and checkpoint/trace hashes')
