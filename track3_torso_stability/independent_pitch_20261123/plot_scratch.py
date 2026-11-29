"""Visualize from-scratch seed heterogeneity without speed-matching exclusions."""
from pathlib import Path
from statistics import mean
import json
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).parent; summary=json.loads((root/'scratch_summary.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(9.4,3.9),layout='constrained'); colors=['#416b91','#c65b38'];groups=('smooth_control','smooth_pitch')
for row in summary['seed_summaries']:
 seed=row['training_seed'];x=[seed-.12,seed+.12];ret=[row['results'][g]['clean']['mean_return'] for g in groups]
 p90=[]
 for g in groups:
  p=root/'records/from_scratch/evaluation'/f'{g}-seed{seed}-clean.json'
  episodes=json.loads(p.read_text())['episodes'];p90.append(mean(x['pitch_abs_p90_deg'] for x in episodes))
 for ax,y in zip(axes,(ret,p90)):
  ax.plot(x,y,color='#9aa5af',lw=1);ax.scatter(x,y,c=colors,s=32,zorder=3)
axes[0].set_ylabel('Original episodic return');axes[1].set_ylabel('Mean episode pitch P90 (°)');axes[1].set_ylim(0,180)
for ax in axes:
 ax.set_xticks(range(5));ax.set_xlabel('Training seed');ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
for c,l in zip(colors,['λ = 0.3 control','λ = 0.3 + pitch rate']):axes[0].scatter([],[],c=c,label=l)
axes[0].legend(frameon=False,fontsize=8,loc='upper left');fig.suptitle('From-scratch outcomes include distinct non-upright gaits',fontsize=11)
fig.savefig(root/'scratch_comparison.png',dpi=220);fig.savefig(root/'scratch_comparison.pdf')
