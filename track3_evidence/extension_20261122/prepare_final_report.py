"""Build report after all five frozen policy pairs have verified records."""
import argparse, json
from pathlib import Path
from docx import Document

def settext(paragraph,text):
    if paragraph.runs:
        paragraph.runs[0].text=text
        for run in paragraph.runs[1:]:run.text=''
    else:paragraph.add_run(text)

def main():
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);args=p.parse_args()
 root=args.workspace
 results=root/'track3_evidence/extension_20261122/results'
 primary=json.loads((results/'primary_5seed_summary.json').read_text())
 fresh=json.loads((results/'fresh_5seed_summary.json').read_text())
 if primary['seeds'] != list(range(5)) or fresh['seeds'] != list(range(5)):raise ValueError('expected five independent seeds')
 clean=primary['conditions']['clean'];noisy=fresh['conditions']['obs_005']
 for g in ('baseline','smooth_0p3'):
  for i in range(5):
   if clean[g]['seeds'][i]['model_sha256'] != noisy[g]['seeds'][i]['model_sha256']:raise ValueError('primary vs fresh model mismatch')
 b=clean['baseline'];s=clean['smooth_0p3'];ratio=100*s['mean_return']/b['mean_return']
 b_inv=noisy['baseline']['long_inversions'];s_inv=noisy['smooth_0p3']['long_inversions']
 stress=fresh['conditions']['obs_010']; b_stress=stress['baseline']['long_inversions'];s_stress=stress['smooth_0p3']['long_inversions']
 bcounts=[r['long_inversions'] for r in noisy['baseline']['seeds']];scounts=[r['long_inversions'] for r in noisy['smooth_0p3']['seeds']]
 phases=[]
 for seed in range(5):
  d=json.loads((results/'phase'/f'phase_seed{seed}.json').read_text())
  if d['training_seed']!=seed:raise ValueError('phase seed mismatch')
  for g,i in [('baseline',0),('smooth_0p3',1)]:
   if d['model_sha256'][i]!=clean[g]['seeds'][seed]['model_sha256']:raise ValueError('phase vs primary model mismatch')
  phases.append(d)
 phase_parts=[]
 for x in phases:
  m=x['matched'];seed=x['training_seed']
  if not m['matched_cycles_per_policy']:phase_parts.append(f"seed {seed}: no matched cycles")
  else:
   y=m['uninterpolated_mean_cycle_l2'];phase_parts.append(f"{seed}: {y[0]:.2f}→{y[1]:.2f} (n={m['matched_cycles_per_policy']})")
 phase_text='; '.join(phase_parts)
 old=root/'reports/Track_3_HalfCheetah_Extension_Interim.docx';d=Document(old)
 updates={
 3:(f'We study whether penalizing abrupt commands improves torso stability without sacrificing locomotion performance in MuJoCo HalfCheetah-v5. We reproduce Soft Actor-Critic (SAC) and compare it with a fixed action-change penalty (λ = 0.3), training each for 500,000 steps per seed across five seeds. The initial three-seed comparison selected the weight; two additional training seeds test it. Original-reward return changes from {b["mean_return"]:,.0f} ± {b["seed_sd_return"]:,.0f} to {s["mean_return"]:,.0f} ± {s["seed_sd_return"]:,.0f} (mean ± sample SD across policies). On 60 new episodes per policy with observation noise σ = 0.05, prolonged inversions total {b_inv}/300 for SAC and {s_inv}/300 for λ = 0.3. Speed-only and cycle-matched analyses reveal differences in the selected running regimes. A separate four-arm, 25,000-step continuation from the initial penalized checkpoints tests torso costs. Pitch-rate shaping lowers matched pitch P90 from 13.43° to 11.88° while retaining 99.6% of the continuation control’s mean clean return. Results characterize both the locomotion trade-off and its dependence on training seed and gait selection.'),
 19:('Primary comparison. Train SAC and λ = 0.3 for 500k steps on seeds 0–2; after development, repeat the fixed comparison on independent training seeds 3–4. Each periodic evaluation uses 30 deterministic episodes (100000–100029). Final evaluations use final_model.zip and episodes 500000–500029 at reset noise 0.1 and 0.2. Observation-noise tests use σ = 0.05 and 0.10 at reset noise 0.1; policies share episode seeds and noise draws. Fresh evaluations use episodes 620000–620059. SD is across trained policies. AUC integrates mean checkpoint return over 50k–500k and divides by that interval.'),
 24:(f'The initial three λ policies retain 85.1% of baseline return (Table 1). Across five seeds, SAC scores {b["mean_return"]:,.0f} ± {b["seed_sd_return"]:,.0f} and λ scores {s["mean_return"]:,.0f} ± {s["seed_sd_return"]:,.0f} ({ratio:.1f}% retention); both added seeds favor λ.'),
 29:(f'In the initial comparison SAC has 7/90 prolonged inversions versus 0/90 for λ = 0.3 at σ = 0.05; all seven baseline events occur in seed 0 (Table 2). On fresh episodes for all five seed pairs, SAC has {b_inv}/300 events and λ = 0.3 has {s_inv}/300; per-seed counts are {bcounts} and {scounts}. At σ = 0.10 counts are {b_stress}/300 versus {s_stress}/300. Episodes describe within-policy variability, not independent training runs.'),
 45:(f'Replays reproduce archived metrics; whole-episode change energy shifts toward 4–7 Hz. On fresh episodes, speed-only matching and complete-cycle matching select different observations. Matching back-thigh landmarks and speed bins gives mean per-cycle action-change L2 (SAC → λ): {phase_text}. A minimum of five steps per cycle is required. Limited overlap and different cycle durations prevent attributing differences to phase alone; four-step sensitivity results are in the extension README.'),
 48:('Limitations. Five independently trained policies support the primary comparison, while the 25k ablation has three parent policies. Noise is synthetic and the coefficient was selected after a sweep. Matching covers only shared upright samples or identifiable cycles.'),
 50:(f'The original three-seed clean-rollout hypothesis was not supported. Across five trained policies, λ = 0.3 retains {ratio:.1f}% of baseline mean clean return; fresh-noise prolonged inversions vary by policy. A same-parent 25k ablation lowers matched pitch P90 from 13.43° to 11.88° with 99.6% mean return retention. Broader independent seeds and better-validated phase landmarks can test generality.')}
 updates[11]=d.paragraphs[11].text.replace('All seeds improve', 'All three initial seeds improve')
 updates[64]=d.paragraphs[64].text+' Track_3_Extension_Evidence.zip contains the five-seed and phase audit records.'
 for i,v in updates.items():settext(d.paragraphs[i],v)
 for table in d.tables:
  for row in table.rows:
   if len(row.cells)>1 and row.cells[0].text.strip()=='Seeds/episode sets':
    for para in row.cells[1].paragraphs:
     if para.runs:
      para.runs[0].text='Training seeds 0–4 (0–2 initial; 3–4 follow-up)'
      for run in para.runs[1:]:run.text=''
 # Preserve the initial three-seed primary table and the secondary ablation provenance.
 for i in (26,30):
  text=d.paragraphs[i].text
  if 'seeds 0–2' not in text:settext(d.paragraphs[i],text+' Initial seeds 0–2.')
 output=root/'reports/Track_3_HalfCheetah_Extended_Report.docx';d.save(output)
 print('Wrote',output,'abstract words',len(updates[3].split()))
if __name__=='__main__':main()
