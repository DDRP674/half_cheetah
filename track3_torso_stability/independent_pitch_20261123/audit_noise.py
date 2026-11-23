"""Check frozen stress follow-up model, condition and trajectory receipts."""
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]);p=json.loads((root/'noise_holdout_protocol.json').read_text());total=0
def sha(path):
 with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for st in ('confirm25','long50'):
 for arm in ('control','pitch_rate_only'):
  for seed in range(5):
   m=p['models'][st][arm][seed]
   if sha(Path(m['path']))!=m['sha256']:raise ValueError('checkpoint hash mismatch')
   for cond,(reset,noise) in p['conditions'].items():
    f=root/'noise_holdout'/st/'evaluation'/f'{arm}-seed{seed}-{cond}.json';d=json.loads(f.read_text())
    exp={'condition':cond,'checkpoint_step':525000 if st=='confirm25' else 550000,'reset_noise_scale':reset,'base_observation_noise_std':noise,'wraps_environment':False,'wraps_policy':False}
    if d['evaluation_spec']!=exp or d['trace_sha256']!=sha(f.with_suffix('.npz')) or d['model_sha256']!=m['sha256']:raise ValueError(f'condition/hash mismatch {f}')
    if [x['episode_seed'] for x in d['episodes']]!=list(range(631000,631120)):raise ValueError('episode mismatch')
    total+=len(d['episodes'])
print(f'Audited {total} fresh-noise episodes, condition specs, model hashes and trajectory hashes')
