import numpy as np
from baseline.baseline_core import make_env
from train import TorsoCost,torso_cost
A=make_env('HalfCheetah-v5',seed=3,reset_noise_scale=.1,action_smoothness_lambda=.3)
B=TorsoCost(make_env('HalfCheetah-v5',seed=3,reset_noise_scale=.1,action_smoothness_lambda=.3),(.1,0.))
oa,_=A.reset(seed=640000);ob,_=B.reset(seed=640000);np.testing.assert_array_equal(oa,ob)
for t in range(30):
 action=np.sin(np.arange(6)+t/3).astype(np.float32)
 xa,ra,ta,tra,_=A.step(action);xb,rb,tb,trb,info=B.step(action)
 np.testing.assert_allclose(xa,xb,rtol=0,atol=0)
 np.testing.assert_allclose(ra-rb,float(torso_cost(xb,.1,0)),rtol=0,atol=1e-12)
 assert ta==tb and tra==trb and info['torso_motion_cost']>=0
A.close();B.close();print('Training reward equals control minus bounded physical pitch-rate cost; trajectories match.')
