"""Check matched scratch configurations, receipts and evaluation conditions."""
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]);protocol=json.loads((root/'scratch_protocol.json').read_text());total=0
arms=('smooth_control','smooth_pitch')
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for seed in range(5):
 configs=[]
 for arm in arms:
  run=root/'from_scratch/results'/arm/f'seed_{seed}'/f'from-scratch-seed-{seed}'
  c=json.loads((run/'config.json').read_text());r=json.loads((run/'pitch_study_receipt.json').read_text());m=run/'models/final_model.zip'
  if r['baseline_train_sha256']!='0c338eb64f48077477ce1c779b7cb1ca033a56f0f342d7f577f7ee6e387bdd16' or r['model_sha256']!=sha(m) or r['implementation_sha256']!=protocol['code_sha256']['from_scratch.py'] or r['torso_wrapper_sha256']!=protocol['code_sha256']['train.py']:raise ValueError(f'checksum mismatch {run}')
  if r['seed']!=seed or r['arm']!=arm or r['training_steps']!=500000 or r['pitch_rate_weight']!=(.1 if arm=='smooth_pitch' else 0.) or r['action_change_weight']!=.3 or r['rate_cap']!=4. or r['training_device']!='cpu':raise ValueError(f'bad receipt {run}')
  c.pop('experiment');configs.append(c)
  for cond,(reset,noise) in protocol['conditions'].items():
   f=root/'from_scratch/evaluation'/f'{arm}-seed{seed}-{cond}.json';d=json.loads(f.read_text());expected={'condition':cond,'checkpoint_step':500000,'reset_noise_scale':reset,'base_observation_noise_std':noise,'wraps_environment':False,'wraps_policy':False}
   if d['evaluation_spec']!=expected or d['model_sha256']!=r['model_sha256'] or d['trace_sha256']!=sha(f.with_suffix('.npz')):raise ValueError(f'bad evaluation {f}')
   rows=d['episodes']
   if [x['episode_seed'] for x in rows]!=list(range(640000,640060)) or any(abs(x['return']-(x['forward_reward']-x['control_cost']))>1e-7 for x in rows):raise ValueError(f'bad reward/episodes {f}')
   total+=len(rows)
 if configs[0]!=configs[1]:raise ValueError(f'unmatched configuration seed {seed}')
print(f'Audited {total} scratch evaluation episodes, equal configurations, training receipts and model/trace hashes')
