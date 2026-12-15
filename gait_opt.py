"""CPU-only paired wrist-first gait optimization; run as python gait_opt.py."""
import argparse, concurrent.futures as cf, itertools, json, math, os
from pathlib import Path
import numpy as np
import crawl as c
from fine_replay import model, PIN_FINE

GROUPS={'cross':[0,1,0,1],'inner_outer':[1,0,0,1],
        'wave':[0,.5,1,1.5]}
BASE=(.53,.38,1.6,.50,'cross')
CTRL=(0.,.38,1.6,.50,'cross')
TRAIN=[(.35,.65,0,0),(.15,.35,0,0),(.60,1.0,0,0),(.25,.85,7,-5),(.50,.50,-7,5)]
HOLDOUT=[(.20,.45,4,7),(.20,.70,-4,-7),(.20,.90,8,-4),(.30,.50,-8,4),
         (.30,.75,5,-8),(.40,.45,-5,8),(.40,.90,0,7),(.50,.60,0,-7),
         (.55,.45,7,0),(.55,.75,-7,0),(.65,.60,5,5),(.65,.95,-5,-5)]
CACHE={}
def job(a):
    pars, env, t = a
    amp,duty,period,phase,group=pars;p,f,rot_x,rot_y=env
    if (p,f) not in CACHE: CACHE[p,f]=model('fine_all',p,f)[0]
    m=CACHE[p,f]
    cycles=round(t/period)
    strat='hold' if amp==0 else 'alternate'
    r,_=c.run(m,strat,amp,duty,[i*phase for i in GROUPS[group]],period=period,cycles=cycles,rot_x=rot_x,rot_y=rot_y)
    sec=cycles*period
    failure=bool(r['warnings'] or r['max_tilt_deg']>65)
    dx=-r['forward_cm']
    per=np.diff([0.]+r['cycle_cm'])
    steady=-float(np.mean(per[cycles//2:]))/period
    score=(.5*dx/sec+.5*steady-.35*abs(r['side_cm'])/sec
        -.003*abs(r['yaw_change_deg'])-3.*failure)
    passed=bool(dx>1.0 and steady>0 and abs(r['side_cm'])<=max(1.,.35*dx) and abs(r['yaw_change_deg'])<=20 and not failure)
    return dict(parameters=pars,condition=env,seconds=sec,wrist_forward_cm=dx,speed_cm_s=dx/sec,steady_cm_s=steady,score=score,passed=passed)|r

def evaluate(ex, pars, conditions, t):
    return list(ex.map(job,((x,u,t) for x,u in itertools.product(pars,conditions)), chunksize=1))
def summary(rs):
    speeds=[r['speed_cm_s'] for r in rs];xs=[r['wrist_forward_cm'] for r in rs]
    return dict(n=len(rs),pass_n=sum(r['passed'] for r in rs),positive_n=sum(x>0 for x in xs),
                mean_speed=float(np.mean(speeds)),median_distance=float(np.median(xs)),
                low_distance=float(np.min(xs)),median_abs_lateral=float(np.median([abs(r['side_cm']) for r in rs])),
                median_abs_yaw=float(np.median([abs(r['yaw_change_deg']) for r in rs])),
                select_score=float(.5*np.quantile([x['score'] for x in rs],.25)+.5*np.mean([x['score'] for x in rs])))
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--out',type=Path,default=Path('optimization'))
    a=p.parse_args(); out=a.out;out.mkdir(exist_ok=True)
    rng=np.random.default_rng(20261202)
    pool=list(itertools.product([.42,.53,.64,.75,.86],[.26,.38,.50,.62,.74],[.8,1.28,1.6,2.56],[.32,.50,.68],GROUPS))
    picks=[BASE]+[(.68,.38,t,.50,'cross') for t in (.8,1.28,1.6,2.56)]
    picks+= [pool[i] for i in rng.choice(len(pool),46,replace=False)]
    picks=list(dict.fromkeys(picks))
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        initial=evaluate(ex,picks,[TRAIN[0]],12.8)
        print('phase 1',len(initial),flush=True)
        finalists=[r['parameters'] for r in sorted(initial,key=lambda r:r['score'],reverse=True)[:12]]
        if BASE not in finalists: finalists.append(BASE)
        tune=evaluate(ex,finalists,TRAIN,12.8)
        rank=sorted([(summary([r for r in tune if r['parameters']==g]),g) for g in finalists],key=lambda x:(x[0]['pass_n'],x[0]['select_score']),reverse=True)
        winner=rank[0][1]
        print('selected',winner,rank[0][0],flush=True)
        (out/'frozen_candidate.json').write_text(json.dumps(dict(winner=winner,baseline=BASE,rank=rank),indent=2))
        holdout=evaluate(ex,[BASE,winner,CTRL],HOLDOUT,12.8)
        long=evaluate(ex,[BASE,winner],[TRAIN[0],HOLDOUT[0],HOLDOUT[11]],38.4)
        print('held out',summary(holdout[:12]),summary(holdout[12:24]),flush=True)
    data=dict(base_commit=c.PIN,fine_commit=PIN_FINE,mujoco=c.mj.__version__,winner=winner,baseline=BASE,
    initial=initial,tune=tune,rank=rank,holdout=holdout,extended=long,
    holdout_summaries={name:summary(holdout[12*i:12*(i+1)]) for i,name in enumerate(('baseline','candidate','idle'))})
    (out/'report.json').write_text(json.dumps(data,indent=2))
if __name__=='__main__':main()
