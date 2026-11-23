from docx import Document
from docx.shared import Pt
src='reports/Track_3_HalfCheetah_Research_Report.docx'
out='reports/Track_3_HalfCheetah_Stability_Interim.docx'
d=Document(src)
def put(i,text):
 p=d.paragraphs[i]
 if p.runs:
  p.runs[0].text=text
  for r in p.runs[1:]:r.text=''
 else:p.add_run(text)
put(3,'We test whether action-change and torso penalties improve the stability of Soft Actor-Critic in HalfCheetah-v5. Across five training seeds, the action-change policy retains 97.5% of baseline mean clean return; in the initial three seeds it does not reduce mean action change or pitch. A same-parent pitch-rate continuation reduces matched-speed pitch, whereas two separate from-scratch models learn persistent inverted gaits. Replays show that forward motion remains rewarded after inversion; the behavior is already present at the first 50k checkpoint. Noise-channel diagnostics identify the height observation as influential. A causal height filter, calibrated using clean observations, improves noisy return on fresh episodes for all ten previously studied policies, without reliably reducing inversions. Additional controlled training and independent-seed validation are in progress; their outcomes are not included in this interim report.')
put(20,'Secondary studies include a five-parent pitch-rate continuation and a separate five-seed from-scratch comparison. To investigate inversion and noisy observations, we replay the failed checkpoints, mask individual noise channels, and evaluate causal height observers on fresh episodes. A controlled upright-cost/noise-training study and independent-seed validation are running; their results are pending.')
put(34,'In a separate 500k from-scratch comparison, mean return is 6,551 → 6,534; each arm has 60/300 clean prolonged inversions, in different seeds. Replaying three clean episodes of each inverted policy shows that they flip within 0.4–0.75 s and remain inverted for 98.6–99.3% of frames while moving forward at approximately 2.5–2.7 m/s. Both behaviors are already present at the first 50k checkpoint. Forward progress receives positive original task reward, consistent with an early persistent reward-compatible gait; the precise optimizer mechanism is not established.')
put(35,'For ten fixed policies at σ = 0.10, restoring only the true height observation increases mean return from 3,064 to 4,470 for the control and 2,903 to 3,962 for the pitch group. This privileged mask is diagnostic. A causal height observer instead uses only measured height and vertical velocity; its per-policy gate is calibrated on eight clean episodes. On 60 fresh episodes per policy, the gate improves control mean return 4,464 → 4,985 at σ = 0.05 and 3,085 → 3,581 at σ = 0.10; for the pitch group the changes are 4,533 → 4,952 and 2,886 → 3,371. Clean and reset-0.2 mean returns are unchanged. At σ = 0.10, prolonged inversions change 66 → 70 and 69 → 69, respectively. These are new episodes of the same previously studied policies, not independent training-seed validation.')
put(48,'Limitations. Five training seeds support the original and secondary comparisons; seeds 0–2 informed development. Noise is synthetic. Observer thresholds require clean calibration, and the gate was designed after inspecting these policies; the fresh-episode test does not establish generalization across training seeds. The gait diagnosis is observational. New from-scratch intervention and independent-policy runs are in progress.')
put(50,'The clean-rollout hypothesis was not supported: λ = 0.3 retained 97.5% of baseline mean return across five seeds but increased measured action change and pitch. A same-parent pitch-rate cost reduced matched pitch while retaining clean return. Inverted policies can exploit forward reward, and filtering height improves noisy return on the studied policies, but neither observation proves a training intervention prevents inverted gaits. Controlled training and validation are pending.')
put(64,'The independent pitch study is documented in track3_torso_stability/independent_pitch_20261123/README.md. The inversion diagnosis, channel masks, observer protocols, model hashes and fresh-episode results are in track3_torso_stability/stability_20261123/README.md. Additional training and independent-seed validation remain in progress.')
put(39,'A. Seed 1, episode 500010: λ = 0.1 gains 281.7 return but increases pitch P90 from 10.0° to 17.2°.')
put(40,'B. Seed 0, episode 518000: at matched rolling speeds near 8.3 m/s, pitch P90 falls from 18.11° to 16.54°.')
put(41,'C. Seed 0, episode 500029, σ = 0.05: SAC flips at 15.50 s; speed falls from 5.60 to 0.13 m/s. The paired λ = 0.3 policy remains upright.')
put(42,'')
put(50,'Action-change regularization did not support the clean-rollout hypothesis. Inverted gaits retain forward reward, and a calibrated height filter improves noisy return on studied policies; new training and independent-policy tests are pending.')
d.save(out)
print(out)
