"""Simulation-only heading experiment, with unchanged v0.3 model and frozen comparators."""
import inspect, math, json, itertools, concurrent.futures as cf
from pathlib import Path
import numpy as np
import crawl as c
from gait_opt import TRAIN, HOLDOUT, BASE, CACHE, GROUPS, summary
from robust_opt import DEV, TEST as TEST03
from fine_replay import model, PIN_FINE

OUT=Path('optimization_wsl_v04_20261202')
V03=(.72,.38,1.6,.5,'cross')
TEST=[(.19,.49,8,1),(.21,.81,-9,6),(.24,.97,2,-8),(.27,.52,-3,-7),
      (.31,.87,1,10),(.36,.46,-2,-10),(.41,.64,10,2),(.45,.89,-10,-3),
      (.48,.41,7,-8),(.51,.81,-7,8),(.57,.59,4,9),(.59,.91,-4,-9),
      (.62,.38,9,6),(.64,.71,-9,-6),(.66,.83,7,7),(.68,1.01,-7,-7)]
DEV4=list(dict.fromkeys(DEV+[TEST03[i] for i in (0,4,8,12)]))
assert not set(TEST)&(set(TRAIN)|set(HOLDOUT)|set(TEST03)|set(DEV4))
# Opposite physical sides of the four-finger row; mean amplitude stays constant.
SIDE=np.array([1,1,-1,-1])
CAP=.10

def pose(q):
    mat=np.zeros(9); c.mj.mju_quat2Mat(mat,q)
    mat=mat.reshape(3,3)
    # ZYX decomposition of the palm frame with finger-forward X, palm normal Z.
    R=mat[:,[2,0,1]]
    return np.rad2deg([math.atan2(R[2,1],R[2,2]), math.asin(np.clip(-R[2,0],-1,1)),
                       math.atan2(R[1,0],R[0,0])]).tolist()

def build_instrumented_replay():
    src=inspect.getsource(c.run)
    def replace(x,y):
        nonlocal src
        assert src.count(x)==1,x
        src=src.replace(x,y)
    replace('trace=False):','trace=False, trim=0., gain=0.):')
    replace('    d.ctrl[:]=q\n','    release=pose(d.qpos[3:7]); d.ctrl[:]=q\n')
    replace('    start=d.qpos[:3].copy()','    onset=pose(d.qpos[3:7]); start=d.qpos[:3].copy()')
    replace('    for i in range(steps*cycles):','    yaw_cycles=[]; heading=0.; trims=[]\n    for i in range(steps*cycles):')
    replace('            d.ctrl[2:]=np.minimum(q[2:]+amp*curl,m.actuator_ctrlrange[2:,1])',
            '            if gain and i % 10 == 0:\n'
            '                fnow=d.xmat[palm_id].reshape(3,3)[:2,2]\n'
            '                h=math.atan2(fnow@side,fnow@fwd)\n'
            '                heading+= (1-math.exp(-10*DT/.12))*(h-heading)\n'
            '            da=float(np.clip(trim-gain*heading,-CAP,CAP)) if (trim or gain) else 0.\n'
            '            if i % 10 == 0: trims.append(da)\n'
            '            a=amp+da*SIDE if da else amp\n'
            '            d.ctrl[2:]=np.minimum(q[2:]+a*curl,m.actuator_ctrlrange[2:,1])')
    replace('        if (i+1)%steps==0: disp.append(float((d.qpos[:2]-start[:2])@fwd))',
            '        if (i+1)%steps==0:\n'
            '            disp.append(float((d.qpos[:2]-start[:2])@fwd))\n'
            '            yaw_cycles.append(pose(d.qpos[3:7])[2])')
    replace('return dict(strategy=strategy,','return dict(release_rpy=release,onset_rpy=onset,cycle_yaw=yaw_cycles,trim_mean=float(np.mean(trims)),trim_cap_frac=float(np.mean(np.abs(trims)>=CAP-1e-12)),strategy=strategy,')
    scope={**vars(c),'pose':pose,'SIDE':SIDE,'CAP':CAP}
    exec(compile(src,'<instrumented crawl.run>','exec'),scope)
    return scope['run']
replay=build_instrumented_replay()

def wrap(x): return float((x+180)%360-180)
def job(args):
    g,(p,f,rx,ry),(trim,gain),cy=args
    if (p,f) not in CACHE: CACHE[p,f]=model('fine_all',p,f)[0]
    m=CACHE[p,f]
    a,d,t,ph,gr=g; group=[x*ph for x in GROUPS[gr]]
    r,_=replay(m,'alternate',a,d,group,period=t,cycles=cy,rot_x=rx,rot_y=ry,trim=trim,gain=gain)
    first=wrap(r['cycle_yaw'][0]-r['onset_rpy'][2])
    later=wrap(r['cycle_yaw'][-1]-r['cycle_yaw'][0])
    x=-r['forward_cm']; y=abs(r['side_cm']); z=abs(r['yaw_change_deg'])
    st=-float(np.mean(np.diff([0.]+r['cycle_cm'])[cy//2:]))/t
    failed=r['warnings'] or r['max_tilt_deg']>65
    passed=bool(x>1 and st>0 and y<=max(1.,.35*x) and z<=20 and not failed)
    return dict(parameters=g,setting=(trim,gain),condition=(p,f,rx,ry),seconds=t*cy,
                first_yaw=first,later_yaw=later,wrist_forward_cm=x,speed_cm_s=x/(t*cy),steady_cm_s=st,
                score=.5*x/(t*cy)+.5*st-.35*y/(t*cy)-.003*z-3.*bool(failed),passed=passed)|r

def evaluate(ex,g,cases,sets,cy=8):
    rows=list(ex.map(job,((g,x,s,cy) for s,x in itertools.product(sets,cases)),chunksize=1))
    return {s:rows[i*len(cases):(i+1)*len(cases)] for i,s in enumerate(sets)}

def packed(r):
    return [{'setting':s,'metrics':stats(x),'rows':x} for s,x in r.items()]

def stats(r):
    x=summary(r)
    return x|dict(reversals=sum(a['wrist_forward_cm']<-.15 for a in r),
        warnings=sum(a['warnings'] for a in r),yaw90=float(np.quantile([abs(a['yaw_change_deg']) for a in r],.90)),
        median_abs_first_yaw=float(np.median([abs(a['first_yaw']) for a in r])),
        median_abs_later_yaw=float(np.median([abs(a['later_yaw']) for a in r])),
        trim_cap_frac=float(np.mean([a['trim_cap_frac'] for a in r])))

def ranking(r,base):
    return (-r['warnings'],-r['reversals'],
            r['mean_speed']>=.8*base['mean_speed'], r['pass_n'],
            -r['median_abs_yaw']-.35*r['yaw90'],r['low_distance'])
def dump(name,data): (OUT/name).write_text(json.dumps(data,indent=2)+'\n')

def main():
    OUT.mkdir(exist_ok=True)
    z=(0.,0.)
    amp,duty,period,ph,gr=V03
    nominal=TRAIN[0][:2]
    m=model('fine_all',*nominal)[0]; CACHE[nominal]=m
    joint_ids=[m.joint(f'rh_finger{i}').id for i in c.AXES[2:]]
    d=c.mj.MjData(m); c.mj.mj_kinematics(m,d)
    R=d.xmat[m.body('rh_base_link').id].reshape(3,3)
    lateral=((d.xanchor[joint_ids]-d.xpos[m.body('rh_base_link').id])@R[:,0]).tolist()
    assert min(lateral[:2])>max(lateral[2:]) or max(lateral[:2])<min(lateral[2:]), lateral
    a,_=c.run(m,'alternate',amp,duty,[0,.5,0,.5],period=period,cycles=8)
    b=job((V03,(*nominal,0,0),z,8))
    assert all(a[k]==b[k] for k in a),[(k,a[k],b[k]) for k in a if a[k]!=b[k]]
    with cf.ProcessPoolExecutor(max_workers=4) as ex:
        s=.04
        diag=evaluate(ex,V03,DEV4,[z,(-s,0.),(s,0.)])
        y0=[r['later_yaw'] for r in diag[z]]
        diffs=[wrap(p['later_yaw']-n['later_yaw']) for p,n in zip(diag[(s,0.)],diag[(-s,0.)])]
        pos=sum(x>1 for x in diffs); neg=sum(x<-1 for x in diffs)
        eligible=max(pos,neg)>=math.ceil(.8*len(diffs)) and max(pos,neg)/(max(1,pos+neg))>=.90
        sign=1 if pos>neg else -1
        choices=[z,(-.04,0.),(.04,0.),(-.075,0.),(.075,0.)]
        if eligible: choices += [(b,sign*k) for b,k in itertools.product((0.,-.025,.025),(.15,.30,.55))]
        dump('diagnostic.json',dict(diffs_deg=diffs,positive=pos,negative=neg,feedback_eligible=eligible,
                                   lateral_joint_m=lateral,rows=packed(diag)))
        print('steering probe',pos,neg,eligible,'signed deltas',np.round(diffs,2).tolist(),flush=True)
        tune=evaluate(ex,V03,DEV4,choices)
        scores={s:stats(rows) for s,rows in tune.items()}
        best=max(choices,key=lambda s:ranking(scores[s],scores[z]))
        dump('freeze.json',dict(candidate=best,policy='P on heading relative to gait onset, 50 Hz / 120 ms filter if eligible',dev=DEV4,test=TEST,
            release_gate='no warnings/no material reversals, strict pass count not worse, mean speed >=90% of v0.3, worst net advance no more than .10 cm below v0.3, and both median and p90 absolute yaw >=20% lower',
            tuned=packed(tune),mujoco=c.mj.__version__,base_commit=c.PIN,fine_commit=PIN_FINE))
        print('frozen',best,scores[best],flush=True)
        runs=evaluate(ex,V03,TEST,list(dict.fromkeys([z,best])))
        old=evaluate(ex,BASE,TEST,[z])[z]
        long=evaluate(ex,V03,[TRAIN[0],TEST[2],TEST[13]],list(dict.fromkeys([z,best])),24)
    S={str(s):stats(r) for s,r in runs.items()}
    x,y=stats(runs[z]),stats(runs[best])
    promote=best!=z and y['warnings']==0 and y['reversals']==0 and y['pass_n']>=x['pass_n'] and y['mean_speed']>=.90*x['mean_speed'] and y['low_distance']>=x['low_distance']-.10 and y['median_abs_yaw']<=.80*x['median_abs_yaw'] and y['yaw90']<=.80*x['yaw90']
    dump('report.json',dict(candidate=best,promoted=promote,old_metrics=stats(old),old=old,test=packed(runs),extended=packed(long)))
    print('old',stats(old),'test',S,'promoted',promote,flush=True)
    ot=np.array([a['onset_rpy'] for a in runs[z]])
    rt=np.array([a['release_rpy'] for a in runs[z]])
    print('release maxabs rpy',np.max(np.abs(rt),axis=0),'onset maxabs rpy',np.max(np.abs(ot),axis=0),flush=True)
if __name__=='__main__': main()
