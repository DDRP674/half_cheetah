import numpy as np
from baseline.baseline_core import GaussianObservationNoise,make_env
from noise_masks import MaskedNoise
seed=812345
def env(cls,*args):return cls(make_env('HalfCheetah-v5',seed=seed,reset_noise_scale=.1),.1,*args)
A=env(GaussianObservationNoise);B=env(MaskedNoise,'full');C=env(MaskedNoise,'except_both');D=make_env('HalfCheetah-v5',seed=seed,reset_noise_scale=.1)
allenv=(A,B,C,D);obs=[e.reset(seed=seed)[0] for e in allenv]
assert obs[-1][0] == D.unwrapped.data.qpos[1] and obs[-1][1] == D.unwrapped.data.qpos[2]
for t in range(50):
 a,b,c,d=obs;np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(a[2:],c[2:]);np.testing.assert_array_equal(c[:2],d[:2])
 action=np.sin(np.arange(6)+t/5).astype(np.float32);out=[e.step(action) for e in allenv];obs=[x[0] for x in out]
for e in allenv:e.close()
print('Full-mask reproduces noise wrapper; shared draws and oracle-clean channels verified')
