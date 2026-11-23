"""Run fixed factorial interventions on the original 500k SAC training path."""
import argparse,hashlib,json
from pathlib import Path
import gymnasium as gym
from baseline import train_mujoco

ARMS={'upright':(.5,0.,0.),'noise':(0.,.05,0.),'upright_noise':(.5,.05,0.),'pitch_upright':(.5,0.,.1)}
class PhysicalRateCost(gym.Wrapper):
 def __init__(self,env,weight):super().__init__(env);self.weight=weight
 def step(self,action):
  obs,reward,terminated,truncated,info=self.env.step(action)
  rate=float(self.env.unwrapped.data.qvel[2]);cost=self.weight*min(abs(rate),4.)**2
  return obs,reward-cost,terminated,truncated,{**info,'physical_pitch_rate_cost':cost}
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--steps',type=int,default=500000);p.add_argument('--eval-freq',type=int,default=50000);p.add_argument('--eval-episodes',type=int,default=30);a=p.parse_args()
 upright,noise,pitch=ARMS[a.arm];original=train_mujoco.make_env
 def factory(*args,**kwargs):
  env=original(*args,**kwargs)
  if pitch and kwargs.get('monitor_path') is not None:env=PhysicalRateCost(env,pitch)
  return env
 train_mujoco.make_env=factory
 argv=['--env-id','HalfCheetah-v5','--algo','sac','--total-steps',str(a.steps),'--eval-freq',str(a.eval_freq),'--eval-episodes',str(a.eval_episodes),'--eval-seed','100000','--seed',str(a.seed),'--reset-noise-scale','.1','--robust-reset-noise-scale','.2','--output-root',str(a.root/'results'),'--experiment',a.arm,'--run-name',f'factorial-seed-{a.seed}','--device','cpu','--action-smoothness-lambda','.3','--torso-upright-lambda',str(upright),'--observation-noise-std',str(noise),'--video-episodes','0','--no-save-replay-buffer']
 args=train_mujoco.build_parser().parse_args(argv);run=train_mujoco.run_training(args)
 receipt={'seed':a.seed,'arm':a.arm,'steps':a.steps,'upright_weight':upright,'training_observation_noise_std':noise,'pitch_rate_weight':pitch,'pitch_rate_cap':4.,'action_smoothness_weight':.3,'model_sha256':sha(run/'models/final_model.zip'),'implementation_sha256':sha(Path(__file__)),'baseline_train_sha256':sha(Path(train_mujoco.__file__))}
 (run/'variant_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
if __name__=='__main__':main()
