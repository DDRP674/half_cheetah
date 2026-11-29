"""Revise report after verifying all continuation and from-scratch results."""
import argparse,json,statistics
from pathlib import Path
from docx import Document

def avg(rows,fn):return statistics.mean(fn(r) for r in rows)
def assign(p,s):
 if p.runs:
  p.runs[0].text=s
  for r in p.runs[1:]:r.text=''
 else:p.add_run(s)
def values(rows):
 valid=[x for x in rows if x['matched']['clean']['paired_episodes']>0]
 return (len(valid),avg(valid,lambda r:r['matched']['clean']['reference']['pitch_abs_p90_deg']), avg(valid,lambda r:r['matched']['clean']['candidate']['pitch_abs_p90_deg']))

def main():
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);a=p.parse_args();root=a.workspace;results=root/'track3_torso_stability/independent_pitch_20261123'
 c25=json.loads((results/'confirm25_summary.json').read_text()); c50=json.loads((results/'long50_summary.json').read_text()); scratch=json.loads((results/'scratch_summary.json').read_text()); noise=json.loads((results/'noise_holdout_summary.json').read_text())
 for x in (c25,c50,scratch):
  if [i['training_seed'] for i in x['seed_summaries']]!=list(range(5)):raise ValueError('expected five seed records')
 n25,a25,b25=values(c25['seed_summaries']);n50,a50,b50=values(c50['seed_summaries']);ns,ass,bss=values(scratch['seed_summaries'])
 count25=sum(r['matched']['clean']['candidate']['pitch_abs_p90_deg'] < r['matched']['clean']['reference']['pitch_abs_p90_deg'] for r in c25['seed_summaries'] if r['matched']['clean']['paired_episodes'])
 count50=sum(r['matched']['clean']['candidate']['pitch_abs_p90_deg'] < r['matched']['clean']['reference']['pitch_abs_p90_deg'] for r in c50['seed_summaries'] if r['matched']['clean']['paired_episodes'])
 counts=sum(r['matched']['clean']['candidate']['pitch_abs_p90_deg'] < r['matched']['clean']['reference']['pitch_abs_p90_deg'] for r in scratch['seed_summaries'] if r['matched']['clean']['paired_episodes'])
 orig=json.loads((root/'track3_evidence/extension_20261122/results/primary_5seed_summary.json').read_text())['conditions']['clean']; orig_ratio=100*orig['smooth_0p3']['mean_return']/orig['baseline']['mean_return']
 ratio25=100*c25['aggregate']['clean']['pitch_rate_only']['return_mean']/c25['aggregate']['clean']['control']['return_mean']; ratio50=100*c50['aggregate']['clean']['pitch_rate_only']['return_mean']/c50['aggregate']['clean']['control']['return_mean'];sr=scratch['aggregate']['clean'];ratios=100*sr['smooth_pitch']['return_mean']/sr['smooth_control']['return_mean']
 n25noise=c25['aggregate']['obs_010'];h=noise['studies']['confirm25']['aggregate']['obs_010']
 s3=sr['smooth_control']['return_mean'];s4=sr['smooth_pitch']['return_mean'];sn=scratch['aggregate']['obs_010']
 scratch_coverage=[(r['matched']['clean']['paired_episodes'],r['matched']['clean']['matched_step_mass_per_group']) for r in scratch['seed_summaries']]
 if scratch_coverage != [(1,11),(0,0),(60,2318),(60,13712),(0,0)]:raise ValueError('Scratch overlap differs; rewrite interpretation after review')
 d=Document(root/'reports/Track_3_HalfCheetah_Extended_Report.docx')
 updates={
 3:(f'We study whether penalizing abrupt commands improves torso stability without sacrificing locomotion performance in MuJoCo HalfCheetah-v5. We reproduce Soft Actor-Critic (SAC) and compare it with a fixed action-change penalty (λ = 0.3), training each for 500,000 steps per seed across five seeds. The initial three-seed comparison selected the weight; two additional training seeds test it. The penalized policies retain {orig_ratio:.1f}% of the baseline mean clean return across five seeds. In a same-parent 25k continuation, an added pitch-rate cost changes matched-speed pitch P90 from {a25:.2f}° to {b25:.2f}° and retains {ratio25:.1f}% of the control mean clean return. A from-scratch 500k comparison retains {ratios:.1f}% of control mean return but learns heterogeneous gaits, leaving little shared speed-matched coverage in several seeds. Noisy evaluations and individual seeds reveal how stability and return vary across policies. All evaluations use the original task reward and deterministic policy actions. The study separates action-level and torso-level penalties under matched training budgets.'),
 12:(d.paragraphs[12].text.replace('All seeds improve', 'All three initial seeds improve')),
 20:('Secondary studies. From each of five λ = 0.3 parents, compare a 25k parent-reward control with a pitch-rate branch; the initial three parents also supply the inversion-cost ablation in Table 3. Each pair uses the same weights, optimizers, last 75k replay transitions, learning rate 10⁻⁴ and interaction seed. The added squared pitch-rate cost has weight 0.10 and cap 4 rad/s; replay rewards are relabeled. Separate pairs continue for 50k. A from-scratch comparison trains λ = 0.3 with or without the same pitch-rate cost for 500k steps on five CPU seeds.'),
 22:('The original three-parent ablation uses episodes 518000–518059. The five-parent 25k, 50k and from-scratch tests use disjoint episode sets 630000–630059, 630100–630159 and 640000–640059. All use original rewards and clean, reset 0.2, and observation-noise σ = 0.05 and 0.10 evaluations where stated. For matched-speed gait metrics, use consecutive frames after 5 s within ±45° and above 1 m/s; balance shared 0.5 m/s bins within each paired episode.'),
 32:(f'The 25k pitch-rate continuation reduces matched-speed clean pitch P90 from {a25:.2f}° to {b25:.2f}° in {count25}/{n25} seeds, including both new parent policies; mean clean return retention is {ratio25:.1f}%. An exploratory 50k continuation gives {a50:.2f}° → {b50:.2f}° ({count50}/{n50} seeds) and {ratio50:.1f}% retention. These are separately trained runs and use different evaluation episodes.'),
 33:(d.paragraphs[33].text+' Initial seeds 0–2.'),
 34:(f'In a separate 500k from-scratch CPU comparison, mean return is {s3:,.0f} → {s4:,.0f} ({ratios:.1f}% retention); each arm has 60/300 clean prolonged inversions, in different seeds. Speed matching covers 1, 0, 60, 60 and 0 episodes for seeds 0–4 (11, 0, 2,318, 13,712 and 0 matched steps). Sparse overlap prevents a reliable five-seed matched-pitch summary.'),
 35:(f'At σ = 0.10, 25k control → pitch-rate prolonged inversions are {n25noise["control"]["inversions"]}/300 → {n25noise["pitch_rate_only"]["inversions"]}/300; a subsequent 120-episode-per-policy noise follow-up gives {h["control"]["inversions"]}/600 → {h["pitch_rate_only"]["inversions"]}/600. Each count repeats episodes within five policies. The extra inversion-only cost was inactive in the original three-seed replay.'),
 48:('Limitations. Five training seeds support the original, continuation and from-scratch comparisons; seeds 0–2 informed development. Noise is synthetic. Matching covers only shared upright-forward samples or identifiable cycles; episode-level inversion counts are clustered by policy.'),
 50:(f'The original clean-rollout hypothesis was not supported; λ = 0.3 retained {orig_ratio:.1f}% of baseline mean clean return across five seeds. A same-parent pitch-rate cost changed matched pitch P90 {a25:.2f}° → {b25:.2f}° with {ratio25:.1f}% mean return retention. From-scratch training retained {ratios:.1f}% mean return but produced heterogeneous gaits with little matched coverage. Noise outcomes vary with policy and episode batch; further tests can study this trade-off.'),
 64:('The recording index is in track3_videos/README.md. The independent pitch study, 25k/50k comparison, fresh-noise follow-up and from-scratch evaluation are documented in track3_torso_stability/independent_pitch_20261123/README.md; Track_3_Pitch_Study_Evidence.zip contains per-episode results, plots and model hashes.')}
 for i,text in updates.items():assign(d.paragraphs[i],text)
 out=root/'reports/Track_3_HalfCheetah_Research_Report.docx';d.save(out);print('Saved',out,'abstract words',len(updates[3].split()))
if __name__=='__main__':main()
