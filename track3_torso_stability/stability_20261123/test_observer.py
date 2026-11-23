import numpy as np
from baseline.baseline_core import make_env,GaussianObservationNoise
from observer_screen import HeightObserver
seed=213432
def make():return GaussianObservationNoise(make_env('HalfCheetah-v5',seed=seed,reset_noise_scale=.1),.1)
a=make();b=HeightObserver(make(),1.0);c=HeightObserver(make(),.5)
obs=[e.reset(seed=seed)[0] for e in (a,b,c)]
for t in range(50):
 np.testing.assert_allclose(obs[0],obs[1],rtol=0,atol=1e-7)
 np.testing.assert_allclose(obs[0][1:],obs[2][1:],rtol=0,atol=0)
 act=np.sin(np.arange(6)+t/5).astype(np.float32);obs=[e.step(act)[0] for e in (a,b,c)]
for e in (a,b,c):e.close()
print('Gain 1 reproduces noisy observation; filter changes height only')
