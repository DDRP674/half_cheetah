"""Five-seed same-parent continuation results with seed-level pairings."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).parent
studies=[json.loads((root/f'{name}_summary.json').read_text()) for name in ('confirm25','long50')]
fig,axes=plt.subplots(2,2,figsize=(9,6.7),layout='constrained')
colors=['#416b91','#c65b38']; labels=['Control','Pitch-rate']
for col,(d,title) in enumerate(zip(studies,('25k continuation','50k continuation'))):
 rows=d['seed_summaries']
 for row in rows:
  s=row['training_seed'];m=row['matched']['clean']; x=np.array([s-.12,s+.12]);
  if m['paired_episodes']:
   y=[m['reference']['pitch_abs_p90_deg'],m['candidate']['pitch_abs_p90_deg']]
   axes[0,col].plot(x,y,color='#9aa5af',lw=1);axes[0,col].scatter(x,y,c=colors,s=28,zorder=3)
  inv=[row['results'][g]['obs_010']['inversions'] for g in ('control','pitch_rate_only')]
  axes[1,col].plot(x,inv,color='#9aa5af',lw=1);axes[1,col].scatter(x,inv,c=colors,s=28,zorder=3)
 for ax in axes[:,col]:
  ax.set_xticks(range(5));ax.set_xlabel('Training seed');ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
 axes[0,col].set_title(title);axes[0,col].set_ylim(7,22);axes[1,col].set_yticks(range(0,21,5));axes[1,col].set_ylim(-.7,20)
axes[0,0].set_ylabel('Matched pitch P90 (°)');axes[1,0].set_ylabel('Long inversions at σ = 0.10\n(out of 60 episodes)')
for c,l in zip(colors,labels): axes[0,1].scatter([],[],c=c,label=l)
axes[0,1].legend(frameon=False,fontsize=9,loc='upper right')
fig.suptitle('Pitch-rate shaping: matched motion and noise response',fontsize=12)
fig.savefig(root/'continuation_comparison.png',dpi=220);fig.savefig(root/'continuation_comparison.pdf')
