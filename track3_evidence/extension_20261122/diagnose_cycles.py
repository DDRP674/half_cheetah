import sys
from pathlib import Path
import numpy as np
from stable_baselines3 import SAC
from baseline.baseline_core import make_env
from phase_matched import local_minima
root=Path(sys.argv[1]); seed=int(sys.argv[2]);group=sys.argv[3]
p=root/'results'/group/f'seed_{seed}'/f'main-rerun-seed-{seed}'/'models/final_model.zip'
m=SAC.load(p,device='cpu');env=make_env('HalfCheetah-v5',seed=620000,reset_noise_scale=.1)
for ep in range(620000,620003):
 obs,_=env.reset(seed=ep); states=[]
 for i in range(1000):
  a,_=m.predict(obs,deterministic=True);obs,r,t,tr,info=env.step(a);states.append([info['x_velocity'],env.unwrapped.data.qpos[2],env.unwrapped.data.qpos[3]])
 st=np.asarray(states); angle=(st[:,1]+np.pi)%(2*np.pi)-np.pi; peaks=local_minima(st[100:,2])+100
 periods=np.diff(peaks); print(ep,'angle range',round(st[100:,2].min(),3),round(st[100:,2].max(),3),'landmarks',len(peaks),'period range',[(int(x),int(np.sum(periods==x))) for x in np.unique(periods)[:20]],'upright_forward_fraction',float(np.mean((abs(angle[100:])<=np.pi/4)&(st[100:,0]>=1))))
env.close()
