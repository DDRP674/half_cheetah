"""Compare action changes in paired speed- and gait-phase-matched cycles.

Cycle landmarks are local minima of the physical back-thigh joint angle.
Candidates are paired within episode and 0.5 m/s cycle-mean-speed bins. Each
cycle is interpolated to 32 equal phase points before averaging spectra.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from stable_baselines3 import SAC
from baseline.baseline_core import make_env

def local_minima(signal):
    """Separated valleys with >=0.1 rad local relief on each side (20-step window)."""
    candidates=[]
    for i in range(1,len(signal)-1):
        if signal[i] < signal[i-1] and signal[i] <= signal[i+1]:
            left=signal[max(0,i-20):i]; right=signal[i+1:min(len(signal),i+21)]
            if len(left) and len(right) and min(np.max(left)-signal[i],np.max(right)-signal[i]) >= .10:
                candidates.append(i)
    chosen=[]
    for i in sorted(candidates,key=lambda k:signal[k]):
        if all(abs(i-j)>=4 for j in chosen): chosen.append(i)
    return np.array(sorted(chosen),dtype=int)

BINS = 32
START = 620000
N = 60
GROUPS = ('baseline', 'smooth_0p3')

def model_file(root, group, seed):
    return root / 'results' / group / f'seed_{seed}' / f'main-rerun-seed-{seed}' / 'models/final_model.zip'

def cycles(root, group, seed, speed_bin, duration_bin, min_cycle_steps):
    path = model_file(root, group, seed)
    model = SAC.load(path, device='cpu')
    if model.num_timesteps != 500000: raise ValueError('unexpected training budget')
    env = make_env('HalfCheetah-v5', seed=START, reset_noise_scale=.1)
    result = []
    step_records = []
    try:
        assert env.unwrapped.model.joint('bthigh').qposadr[0] == 3
        for ep in range(START, START + N):
            obs, _ = env.reset(seed=ep)
            commands, states = [], []
            for _ in range(1000):
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, info = env.step(action)
                commands.append(np.asarray(action, dtype=np.float64))
                states.append([info['x_velocity'], env.unwrapped.data.qpos[2], env.unwrapped.data.qpos[3]])
            a=np.asarray(commands); state=np.asarray(states)
            angle=(state[:,1]+np.pi)%(2*np.pi)-np.pi
            upright=(np.abs(angle)<=np.pi/4)&(state[:,0]>=1)
            keep=upright[101:] & upright[100:-1]
            step_records.append((np.floor(state[101:,0]/speed_bin).astype(int)[keep],
                                 np.linalg.norm(np.diff(a[100:],axis=0),axis=1)[keep]))
            assert terminated or truncated
            # Remove the transient and require repeated, resolved joint minima.
            peaks=local_minima(state[100:,2])
            peaks=peaks+100
            epcycles=[]
            for left,right in zip(peaks[:-1],peaks[1:]):
                length=right-left
                if not min_cycle_steps <= length <= 40: continue
                seg=state[left:right]; angle=(seg[:,1]+np.pi)%(2*np.pi)-np.pi
                if not ((np.abs(angle)<=np.pi/4).all() and (seg[:,0]>=1).all()): continue
                speed=float(seg[:,0].mean())
                # Real per-step changes, interpolated on the observed cycle phase.
                delta=a[left+1:right+1]-a[left:right]
                phase=np.arange(length)/length
                target=np.arange(BINS)/BINS
                closed_phase=np.r_[phase,1.0]
                samples=np.column_stack([np.interp(target,closed_phase,np.r_[delta[:,j],delta[0,j]]) for j in range(6)])
                key = (int(np.floor(speed/speed_bin)), int(np.floor(length*.05/duration_bin))) if duration_bin else int(np.floor(speed/speed_bin))
                epcycles.append((key,speed,length,samples,float(np.linalg.norm(delta,axis=1).mean())))
            result.append(epcycles)
    finally: env.close()
    return result, hashlib.sha256(path.read_bytes()).hexdigest(), step_records

def compare(a,b):
    sum_l2=np.zeros((2,BINS)); sum_power=np.zeros((2,BINS//2+1)); count=0; lens=[[],[]]; speeds=[[],[]]; raw=[[],[]]; matched_episodes=0
    for ca,cb in zip(a,b):
        before=count
        for speed_bin in sorted(set(x[0] for x in ca)&set(x[0] for x in cb)):
            aa=sorted((x for x in ca if x[0]==speed_bin),key=lambda x:x[1])
            bb=sorted((x for x in cb if x[0]==speed_bin),key=lambda x:x[1])
            n=min(len(aa),len(bb))
            # Deterministic quantile subsampling avoids arbitrary first-cycle bias.
            aa=[aa[i] for i in np.linspace(0,len(aa)-1,n,dtype=int)]
            bb=[bb[i] for i in np.linspace(0,len(bb)-1,n,dtype=int)]
            for pair in zip(aa,bb):
                for g,x in enumerate(pair):
                    arr=x[3]; sum_l2[g]+=np.linalg.norm(arr,axis=1)
                    power=np.square(np.abs(np.fft.rfft(arr,axis=0))).sum(axis=1)/BINS**2
                    power[1:-1]*=2
                    sum_power[g]+=power
                    lens[g].append(x[2]*.05); speeds[g].append(x[1]); raw[g].append(x[4])
                count+=1
        matched_episodes += count > before
    if not count:
        return {'matched_cycles_per_policy':0,'matched_episodes':0,'eligible_cycles_by_policy':[sum(map(len,a)),sum(map(len,b))], 'uninterpolated_mean_cycle_l2':None,'phase_mean_action_change_l2':None,'mean_action_change_l2':None,'phase_harmonic_power':None,'mean_cycle_seconds':None,'mean_cycle_speed_m_s':None, 'speed_bin_counts_by_policy':[{str(k):sum(1 for ep in group for x in ep if x[0]==k) for k in sorted(set(x[0] for ep in group for x in ep))} for group in (a,b)]}
    return {'matched_cycles_per_policy':count,'matched_episodes':matched_episodes,'eligible_cycles_by_policy':[sum(map(len,a)),sum(map(len,b))], 'uninterpolated_mean_cycle_l2':[float(np.mean(x)) for x in raw],'phase_mean_action_change_l2':(sum_l2/count).tolist(),
       'mean_action_change_l2':(sum_l2.mean(axis=1)/count).tolist(),
       'phase_harmonic_power':(sum_power/count).tolist(),
       'mean_cycle_seconds':[float(np.mean(x)) for x in lens],
       'mean_cycle_speed_m_s':[float(np.mean(x)) for x in speeds]}

def match_steps(a,b):
    totals=np.zeros(2); count=0
    for (bins_a,vals_a),(bins_b,vals_b) in zip(a,b):
        for k in np.intersect1d(bins_a,bins_b):
            va=vals_a[bins_a==k]; vb=vals_b[bins_b==k]
            n=min(len(va),len(vb)); totals += n*np.array([va.mean(),vb.mean()]);count+=n
    return {'matched_step_mass_per_group':count,'mean_l2_by_policy':(totals/count).tolist() if count else None}

def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('output',type=Path);p.add_argument('seed',type=int);p.add_argument('--speed-bin',type=float,default=.5);p.add_argument('--duration-bin',type=float,default=0);p.add_argument('--min-cycle-steps',type=int,default=5)
    args=p.parse_args();
    if args.speed_bin <= 0 or args.duration_bin < 0 or args.min_cycle_steps < 4: p.error('invalid bin width or minimum cycle length')
    records=[cycles(args.root,g,args.seed,args.speed_bin,args.duration_bin,args.min_cycle_steps) for g in GROUPS]
    result={'training_seed':args.seed,'episode_range':[START,START+N-1], 'episodes':N,'cycle_landmark':'local minimum of back thigh angle, >=0.10 rad relief on both sides within 20 steps, >=4 samples apart','cycle_limits_steps':[args.min_cycle_steps,40], 'phase_bins':BINS,'speed_bin_m_s':args.speed_bin,'duration_bin_s':args.duration_bin,'settle_seconds':5,'groups':GROUPS,'model_sha256':[r[1] for r in records], 'matched':compare(records[0][0],records[1][0]), 'speed_only':match_steps(records[0][2],records[1][2])}
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/f'phase_seed{args.seed}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'seed':args.seed,'matched':result['matched']['matched_cycles_per_policy'],'l2':result['matched']['mean_action_change_l2']}),flush=True)
if __name__=='__main__':main()
