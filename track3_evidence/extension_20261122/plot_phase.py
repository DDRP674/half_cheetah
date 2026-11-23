"""Plot available seed-level results from the phase-matched audit."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
root=Path(__file__).parent/'results'/'phase'
records=[json.loads(p.read_text()) for p in sorted(root.glob('phase_seed*.json'))]
records=[d for d in records if d['matched']['matched_cycles_per_policy']>0]
fig,ax=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
for d in records:
 m=d['matched'];x=d['training_seed']; y=m['uninterpolated_mean_cycle_l2']
 ax[0].plot([x-.12,x+.12],y,color='#8996a8',linewidth=1.2)
 ax[0].scatter([x-.12,x+.12],y,c=['#285a86','#d16a33'],s=32,zorder=3)
 ax[0].annotate(f"n={m['matched_cycles_per_policy']}",(x,max(y)+.035),ha='center',fontsize=8)
 p=np.asarray(m['phase_mean_action_change_l2']);ax[1].plot(np.arange(32)/32,p[1]-p[0],linewidth=1.2,label=f"Seed {x}")
ax[0].margins(y=.20);ax[0].set_xticks([d['training_seed'] for d in records]);ax[0].set_xlabel('Training seed');ax[0].set_ylabel('Mean per-cycle action-change L2')
ax[0].scatter([],[],c='#285a86',label='SAC');ax[0].scatter([],[],c='#d16a33',label='λ = 0.3');ax[0].legend(frameon=False,fontsize=8)
ax[1].axhline(0,color='gray',linewidth=.7);ax[1].set_xlabel('Phase from back-thigh minimum');ax[1].set_ylabel('Phase-interpolated L2 difference');ax[1].legend(frameon=False,fontsize=8)
for a in ax:a.spines[['top','right']].set_visible(False);a.grid(axis='y',alpha=.2)
fig.suptitle('Seed 4: no matched cycles under the five-step rule',fontsize=9)
fig.savefig(root.parent/'phase_matched_comparison.png',dpi=200)
