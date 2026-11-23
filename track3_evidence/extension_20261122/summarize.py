"""Summarize fresh paired episodes, training-seed variation and phase audit."""
import argparse, csv, json, statistics
from pathlib import Path

GROUPS=('baseline','smooth_0p3')
CONDITIONS=('clean','reset_02','obs_005','obs_010')

def mean(xs): return statistics.mean(xs)
def sd(xs): return statistics.stdev(xs) if len(xs)>1 else 0.
def read_cell(root,group,seed,condition,expected_start,n):
    prefix=root/f'{group}-seed{seed}_{condition}'
    receipt=json.loads(prefix.with_name(prefix.name+'_receipt.json').read_text())
    with prefix.with_name(prefix.name+'_episodes.csv').open() as stream: rows=list(csv.DictReader(stream))
    ids=[int(x['episode_seed']) for x in rows]
    if ids!=list(range(expected_start,expected_start+n)):raise ValueError(f'incorrect episode IDs {prefix}')
    if receipt['episode_seeds']!=[ids[0],ids[-1]] or receipt['episodes']!=n:raise ValueError(f'bad receipt {prefix}')
    returns=[float(x['return']) for x in rows]
    if any(abs(float(x['return']) - (float(x['forward_reward']) - float(x['control_cost']))) > 1e-7 for x in rows):
        raise ValueError(f'original reward decomposition differs {prefix}')
    return {'training_seed':seed,'model_sha256':receipt['model_sha256'],'mean_return':mean(returns),
       'mean_speed':mean(float(x['mean_x_velocity']) for x in rows),
       'mean_action_change_l2':mean(float(x['mean_action_change_l2']) for x in rows),
       'long_inversions':sum(float(x['upside_down_fraction'])>.1 for x in rows),'episodes':n,
       'episode_returns':returns}

def summarize(root,seeds,start,n):
    output={}
    for condition in CONDITIONS:
        cells={g:[read_cell(root,g,s,condition,start,n) for s in seeds] for g in GROUPS}
        for a,b in zip(cells['baseline'],cells['smooth_0p3']):
            if a['training_seed']!=b['training_seed']:raise ValueError('unpaired training seeds')
        output[condition]={g:{'seeds':rows,'mean_return':mean(r['mean_return'] for r in rows),
            'seed_sd_return':sd([r['mean_return'] for r in rows]),
            'long_inversions':sum(r['long_inversions'] for r in rows)} for g,rows in cells.items()}
        output[condition]['seed_return_differences']=[b['mean_return']-a['mean_return'] for a,b in zip(cells['baseline'],cells['smooth_0p3'])]
    for g in GROUPS:
        for i, seed in enumerate(seeds):
            hashes={output[c][g]['seeds'][i]['model_sha256'] for c in CONDITIONS}
            if len(hashes)!=1: raise ValueError(f'model hash differs across conditions for {g}, seed {seed}')
    return output

def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--seeds',type=int,nargs='+',required=True);p.add_argument('--episode-start',type=int,default=620000);p.add_argument('--episodes',type=int,default=60);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    report={'seeds':args.seeds,'episode_range':[args.episode_start,args.episode_start+args.episodes-1], 'conditions':summarize(args.root,args.seeds,args.episode_start,args.episodes)}
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
