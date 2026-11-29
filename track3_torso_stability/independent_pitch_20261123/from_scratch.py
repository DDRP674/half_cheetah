"""From-scratch SAC comparison; wrap training reward only, retain original evaluation."""
import argparse,json,hashlib,sys
from pathlib import Path
from baseline import train_mujoco
from train import TorsoCost


def digest(path):
 with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
 p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--seed',type=int,choices=range(5),required=True);p.add_argument('--arm',choices=('smooth_control','smooth_pitch'),required=True);p.add_argument('--steps',type=int,default=500000);p.add_argument('--eval-freq',type=int,default=50000);p.add_argument('--eval-episodes',type=int,default=30);args=p.parse_args()
 original=train_mujoco.make_env
 def make(*a,**kw):
  env=original(*a,**kw)
  if args.arm=='smooth_pitch' and kw.get('monitor_path') is not None:
   env=TorsoCost(env,(.1,0.))
  return env
 train_mujoco.make_env=make
 argv=['--env-id','HalfCheetah-v5','--algo','sac','--total-steps',str(args.steps),'--eval-freq',str(args.eval_freq),'--eval-episodes',str(args.eval_episodes),'--eval-seed','100000','--seed',str(args.seed),'--reset-noise-scale','.1','--robust-reset-noise-scale','.2','--output-root',str(args.output/'results'),'--experiment',args.arm,'--run-name',f'from-scratch-seed-{args.seed}','--device','cpu','--action-smoothness-lambda','.3','--video-episodes','0','--no-save-replay-buffer']
 config=train_mujoco.build_parser().parse_args(argv)
 run=train_mujoco.run_training(config)
 receipt={'seed':args.seed,'arm':args.arm,'training_steps':args.steps,'pitch_rate_weight':.1 if args.arm=='smooth_pitch' else 0.,'rate_cap':4.,'action_change_weight':.3,'training_device':'cpu','model_sha256':digest(run/'models/final_model.zip'),'implementation_sha256':digest(Path(__file__)),'torso_wrapper_sha256':digest(Path(__file__).with_name('train.py')),'baseline_train_sha256':digest(Path(train_mujoco.__file__))}
 (run/'pitch_study_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
if __name__=='__main__':main()
