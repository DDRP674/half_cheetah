import numpy as np
from baseline.baseline_core import make_env,GaussianObservationNoise
from gated_observer import GatedHeight
seed=731251
def make():return GaussianObservationNoise(make_env('HalfCheetah-v5',seed=seed,reset_noise_scale=.1),.1)
a=make();b=GatedHeight(make(),1e9);c=GatedHeight(make(),1e-9);obs=[e.reset(seed=seed)[0] for e in (a,b,c)]
activated=False
for t in range(50):
 np.testing.assert_array_equal(obs[0],obs[1]);np.testing.assert_array_equal(obs[0][1:],obs[2][1:]);activated |= c.active
 action=np.sin(np.arange(6)+t/5).astype(np.float32);obs=[e.step(action)[0] for e in (a,b,c)]
assert activated
for e in (a,b,c):e.close()
print('Inactive gate is identity; active gate changes only height; detection activates')
