"""Lock the prespecified intervention choice using development results only."""
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]);protocol=json.loads((root/'validation_protocol.json').read_text());dev=root/'factorial_summary.json'
with dev.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
r=json.loads(dev.read_text());groups=r['arms'];comparisons={};selected={}
for block,control,candidates in [('smooth','smooth_control',('upright','noise','upright_noise')),('pitch','smooth_pitch',('pitch_upright',))]:
 ref=groups[control];qualifying=[]
 for candidate in candidates:
  x=groups[candidate]
  tests={'clean_inversions_fewer':x['clean']['inversions']<ref['clean']['inversions'],
   'clean_return_retained':x['clean']['return_mean']>=.98*ref['clean']['return_mean'],
   'noise_005_return_not_lower':x['obs_005']['return_mean']>=ref['obs_005']['return_mean'],
   'noise_010_return_not_lower':x['obs_010']['return_mean']>=ref['obs_010']['return_mean'],
   'noise_005_inversions_not_higher':x['obs_005']['inversions']<=ref['obs_005']['inversions'],
   'noise_010_inversions_not_higher':x['obs_010']['inversions']<=ref['obs_010']['inversions']}
  ratio=min(x[c]['return_mean']/ref[c]['return_mean'] for c in ('obs_005','obs_010'))
  comparisons[candidate]={'control':control,'tests':tests,'qualifies':all(tests.values()),'minimum_noise_return_ratio':ratio}
  if all(tests.values()):qualifying.append((-ratio,candidate))
 selected[block]={'control':control,'candidate':sorted(qualifying)[0][1] if qualifying else None}
out={'development_summary_sha256':digest,'protocol_sha256':hashlib.sha256((root/'validation_protocol.json').read_bytes()).hexdigest(),'selection':selected,'comparisons':comparisons,'note':'selection uses all five observed development seeds; validation seeds were not read'}
target=root/'selection.json'
if target.exists():raise FileExistsError(target)
target.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
