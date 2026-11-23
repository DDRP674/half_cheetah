from docx import Document
src='reports/Track_3_HalfCheetah_Stability_Interim.docx'
out='reports/Track_3_HalfCheetah_Stability_Report.docx'
d=Document(src)
def put(i,t):
 p=d.paragraphs[i]
 if p.runs:
  p.runs[0].text=t
  for r in p.runs[1:]:r.text=''
 else:p.add_run(t)
put(3,'We study torso stability in HalfCheetah-v5 using Soft Actor-Critic (SAC). Across five seeds, an action-change penalty retains 97.5% of baseline mean clean return; initial-seed action change and pitch do not improve. Two from-scratch policies learn persistent inverted gaits, which continue to receive forward reward. A controlled five-seed development study selects an upright-orientation penalty, with and without an additional pitch-rate penalty. On three new training seeds, clean prolonged inversions decrease from 120/180 to 2/180 and from 60/180 to 2/180, respectively. A causal, clean-calibrated height filter also improves noisy returns on these new policies, without consistently reducing inversions. Each group contains only three independent validation policies.')
put(12,'All three initial SAC seeds improve during training (Figure 1), with final returns 9,596, 7,261 and 7,035. The seed spread is consistent with different learned gaits. The RL Zoo score is a reference under a different environment and budget [5].')
put(20,'Secondary studies include a five-parent pitch-rate continuation and a separate five-seed from-scratch comparison. For inversion and noise, we replay failed policies and mask observation channels. A 500k from-scratch study compares upright-orientation cost, Gaussian observation noise during training, and their combination against controls on five development seeds. A pitch-rate control is compared separately with pitch plus upright cost. Candidate rules are fixed before three new training seeds are inspected; all evaluations use original task reward.')
put(34,'Two inverted from-scratch policies flip within 0.4–0.75 s, remain inverted for 98.6–99.3% of frames, and move forward at 2.5–2.7 m/s. Both are already inverted at their first 50k checkpoint. This is consistent with a persistent reward-compatible gait. On five development seeds, adding the training cost 0.5(1 − cos pitch) reduces clean prolonged inversions from 60/300 to 0/300 in both control and pitch-control comparisons. These candidates satisfy predeclared return and noise criteria; noise-only and upright-plus-noise fail clean-return retention.')
put(35,'On three independently trained seeds, clean inversions change from 120/180 to 2/180 with upright cost and from 60/180 to 2/180 with pitch plus upright cost; mean original returns change 3,915 → 7,850 and 5,918 → 9,768. At σ = 0.10, counts change 121 → 10 and 62 → 1; returns change 2,095 → 4,022 and 2,516 → 3,602. The control groups contain two and one clean-inverted policies, respectively; episodes within a policy are not independent training runs. Height-channel masking motivates a causal height filter requiring eight clean calibration episodes per policy. On new control policies at σ = 0.10, raw → gated returns are 2,110 → 2,445 and 2,455 → 2,983; inversions change 120 → 123 and 67 → 63. Clean mean returns are unchanged. Filtering improves return here but does not reliably prevent inversion.')
put(48,'Limitations. Only three independent training seeds per arm test the selected interventions; episodic counts do not increase the number of independent policies. Large mean differences partly reflect inverted control seeds. Observation noise is synthetic; the post-hoc gate requires clean per-policy calibration. The gait diagnosis is observational, and speed or phase matching covers only shared eligible samples.')
put(50,'Upright cost reduced inversions in this limited validation; calibrated height filtering improved noisy return without consistently reducing inversions.')
put(64,'The pitch study is documented in track3_torso_stability/independent_pitch_20261123/README.md. The inversion diagnosis, frozen selection, factorial and independent validation results, and observer protocols are in track3_torso_stability/stability_20261123/README.md. Full checkpoints and episode traces remain on TAI.')
for row in d.tables[2].rows[:-1]:
 for cell in row.cells:
  for p in cell.paragraphs:p.paragraph_format.keep_with_next=True
d.save(out);print(out)
