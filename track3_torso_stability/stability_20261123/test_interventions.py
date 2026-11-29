import numpy as np
from baseline.baseline_core import make_env
from variant_train import PhysicalRateCost
seed=72
base=make_env('HalfCheetah-v5',seed=seed,reset_noise_scale=.1,action_smoothness_lambda=.3)
upright=make_env('HalfCheetah-v5',seed=seed,reset_noise_scale=.1,action_smoothness_lambda=.3,torso_upright_lambda=.5)
noise=make_env('HalfCheetah-v5',seed=seed,reset_noise_scale=.1,action_smoothness_lambda=.3,observation_noise_std=.05)
pitch=PhysicalRateCost(make_env('HalfCheetah-v5',seed=seed,reset_noise_scale=.1,action_smoothness_lambda=.3,torso_upright_lambda=.5),.1)
envs=(base,upright,noise,pitch)
for e in envs:e.reset(seed=seed)
for t in range(50):
 a=np.sin(np.arange(6)+t/5).astype(np.float32);results=[e.step(a) for e in envs]
 states=[e.unwrapped.data.qpos.copy() for e in envs]
 for state in states[1:]:np.testing.assert_allclose(states[0],state,atol=0,rtol=0)
 expected_u=.5*(1-np.cos(states[0][2]));expected_p=.1*min(abs(pitch.unwrapped.data.qvel[2]),4)**2
 np.testing.assert_allclose(results[0][1]-results[1][1],expected_u,atol=1e-12)
 np.testing.assert_allclose(results[0][1]-results[2][1],0,atol=1e-12)
 np.testing.assert_allclose(results[1][1]-results[3][1],expected_p,atol=1e-12)
for e in envs:e.close()
print('Fixed-action reward, physical-state costs and noise-wrapper dynamics verified')
