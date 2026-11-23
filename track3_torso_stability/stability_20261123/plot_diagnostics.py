"""Plot checkpoint inversion persistence and gated observer follow-up."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
root=Path(__file__).parent
x=json.loads((root/'diagnosis.json').read_text()); fig,axes=plt.subplots(1,2,figsize=(8.8,3.6),layout='constrained')
for g,s,label in [('smooth_control',1,'Smooth control, seed 1'),('smooth_pitch',4,'Pitch-rate, seed 4')]:
 rows=[r for r in x['checkpoint_curves'] if r['group']==g and r['seed']==s]; steps=[r['step']/1000 for r in rows]
 axes[0].plot(steps,[100*r['inverted_fraction'] for r in rows],marker='o',ms=3,label=label);axes[1].plot(steps,[r['return'] for r in rows],marker='o',ms=3,label=label)
axes[0].set_ylabel('Inverted frames (%)');axes[0].set_ylim(0,105);axes[1].set_ylabel('Original episodic return');axes[0].legend(frameon=False,fontsize=8)
for a in axes:a.set_xlabel('Training steps (thousands)');a.grid(alpha=.2);a.spines[['top','right']].set_visible(False)
fig.suptitle('Inverted gaits persist while task return rises',fontsize=11);fig.savefig(root/'inversion_diagnosis.png',dpi=220);fig.savefig(root/'inversion_diagnosis.pdf')
y=json.loads((root/'gate_followup_summary.json').read_text())['groups'];fig,axes=plt.subplots(1,2,figsize=(8.8,3.6),layout='constrained')
for ax,g,title in zip(axes,('smooth_control','smooth_pitch'),('Smooth control','Pitch-rate policies')):
 for seed in range(5):
  vals=[]
  for c in ('clean','obs_005','obs_010'):
   a=y[g]['raw'][c]['per_seed'][seed]['return'];b=y[g]['gate'][c]['per_seed'][seed]['return'];vals.append(100*(b/a-1))
  ax.plot(range(3),vals,marker='o',ms=4,label=f'Seed {seed}')
 ax.axhline(0,color='#777',lw=.8);ax.set_xticks(range(3),['Clean','σ = 0.05','σ = 0.10']);ax.set_title(title);ax.set_ylim(-3,35);ax.set_ylabel('Return change vs raw (%)');ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
axes[1].legend(frameon=False,fontsize=7,loc='upper left');fig.suptitle('Gated observer: follow-up on fixed policies',fontsize=11);fig.savefig(root/'gated_observer_followup.png',dpi=220);fig.savefig(root/'gated_observer_followup.pdf')
