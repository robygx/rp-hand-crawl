"""Simulation-only startup comparison. Restore the full integration state for every arm."""
import inspect, itertools, concurrent.futures as cf, json, math
from pathlib import Path
import numpy as np
import crawl as c
import heading_opt as h
from onset_audit import yaw_xy
O=Path('startup_wsl_20261202')
DT=c.DT; N=round(12.8/DT); M=round(6.4/DT)
STATE=c.mj.mjtState.mjSTATE_INTEGRATION
INIT=inspect.getsource(c.run).split('    start=d.qpos[:3].copy()')[0]+'    return d,palm_id,q\n'
SCOPE=dict(vars(c));exec(INIT,SCOPE)
init=SCOPE['run']
DEV=list(itertools.product([(.35,.65),(.24,.51),(.55,.89)],[(0.,0.),(0.,-.14),(0.,-.22),(.22,0.)]))
TEST=list(itertools.product([(.20,.47),(.28,.83),(.41,.59),(.49,.91),(.61,.70)],
    [(0.,0.),(.023,-.157),(-.031,-.192),(.018,-.225)]))
assert not set(DEV)&set(TEST)
def setup(case):
    (p,f),torque=case
    if (p,f) not in h.CACHE:h.CACHE[p,f]=h.model('fine_all',p,f)[0]
    m=h.CACHE[p,f];d,b,q=init(m,'hold',.72,.38,[0,.5,0,.5])
    n=round(.080/DT)
    for i in range(n):
        d.xfrc_applied[b,3:5]=np.asarray(torque)*math.sin(math.pi*(i+.5)/n)
        c.mj.mj_step(m,d)
    d.xfrc_applied[b,:]=0.
    state=np.empty(c.mj.mj_stateSize(m,STATE));c.mj.mj_getState(m,d,state,STATE)
    return m,b,q,state
def simulate(m,b,q,state,policy):
    mode,threshold,dwell=policy
    d=c.mj.MjData(m); c.mj.mj_setState(m,d,state,STATE)
    back=np.empty_like(state); c.mj.mj_getState(m,d,back,STATE)
    assert np.array_equal(back,state)
    root=d.qpos[:2].copy(); forward=yaw_xy(d.qpos[3:7]);side=forward[::-1]*[-1.,1.]
    assert not np.any(d.xfrc_applied)
    start=None; consecutive=0; active0=None; active6=None
    peak=0.; tiltmax=0.; rate0=float(np.linalg.norm(d.qvel[3:6])); start_rate=None
    floor_hold=q.copy()
    fixed_step=round(threshold/DT)
    end_wait=round(.8/DT)
    cycle=round(1.6/DT)
    group=np.array([0,.5,0,.5])
    for i in range(N):
        if start is None and mode!='idle':
            if mode=='gate' and i%5==0 and i<=end_wait: # 100 Hz ideal simulated angular-rate reads
                rate=float(np.linalg.norm(d.qvel[3:6]))
                consecutive=consecutive+1 if rate<=threshold else 0
            ready=(mode=='fixed' and i==fixed_step) or (mode=='gate' and consecutive>=round(dwell/(DT*5))+1)
            if ready:
                start=i;active0=d.qpos[:2].copy();start_rate=float(np.linalg.norm(d.qvel[3:6]))
        if start is not None:
            phase=(((i-start)%cycle)/cycle+group)%1.
            curl=np.where(phase<.38,phase/.38,(1-phase)/.62)
            curl=.5-.5*np.cos(np.pi*curl)
            d.ctrl[2:]=np.minimum(q[2:]+.72*curl,m.actuator_ctrlrange[2:,1])
        else:d.ctrl[:]=floor_hold
        c.mj.mj_step(m,d)
        delta=d.qpos[:2]-root
        peak=max(peak,abs(float(delta@side))*100)
        tiltmax=max(tiltmax,float(np.rad2deg(np.arccos(np.clip(d.xmat[b].reshape(3,3)[2,1],-1,1)))))
        if start is not None and i+1-start==M: active6=float((d.qpos[:2]-active0)@forward)*100
    dx=float(delta@forward)*100; y=float(delta@side)*100
    f=yaw_xy(d.qpos[3:7]); angle=math.degrees(math.atan2(f@side,f@forward))
    warnings=int(sum(w.number for w in d.warning))
    return dict(dx=dx,end_ct=y,peak_ct=peak,end_yaw=angle,active6=active6,ready_s=None if start is None else start*DT,
        ready_rate=start_rate,timeout=mode=='gate' and start is None,release_rate=rate0,warnings=warnings,max_tilt=tiltmax)
def job(a):
    case,policy=a
    return dict(case=case,policy=policy)|simulate(*setup(case),policy)
def summary(rows):
    initial=[d['ready_s'] for d in rows if d['ready_s'] is not None]
    active=[d['active6'] for d in rows if d['active6'] is not None]
    return dict(n=len(rows),mean=float(np.mean([d['dx'] for d in rows])),worst=min(d['dx'] for d in rows),
        reverse=sum(d['dx']<-.15 for d in rows),timeout=sum(d['timeout'] for d in rows),
        warnings=sum(d['warnings'] for d in rows),peak90=float(np.quantile([d['peak_ct'] for d in rows],.9)),
        median_active6=float(np.median(active)) if active else None,median_wait=float(np.median(initial)) if initial else None,
        max_wait=max(initial,default=None))
def run(ex,groups,arms):
    results=list(ex.map(job,itertools.product(groups,arms),chunksize=1))
    return {arm:[r for r in results if r['policy']==arm] for arm in arms}
def pack(result):
    return [dict(policy=k,summary=summary(v),rows=v) for k,v in result.items()]
def rank(rows,idx):
    all_=summary(rows); s=summary([rows[i] for i in idx])
    return (-all_['warnings'],-all_['timeout'],-all_['reverse'],s['worst'],s['mean'],all_['mean'], -(all_['median_wait'] or 0.))
def main():
    O.mkdir(exist_ok=True)
    immediate=('fixed',0.,0.); idle=('idle',0.,0.)
    g=[('gate',a,b) for a,b in itertools.product((.3,.7,1.2),(.05,.10))]
    f=[('fixed',v,0.) for v in (.10,.20,.35,.50)]
    idx=[i for i,x in enumerate(DEV) if x[1]==(0.,-.22)]
    with cf.ProcessPoolExecutor(max_workers=4) as ex:
        d=run(ex,DEV,[immediate,idle]+f+g)
        fav_f=max(f,key=lambda a:rank(d[a],idx));fav_g=max(g,key=lambda a:rank(d[a],idx))
        (O/'freeze.json').write_text(json.dumps(dict(fixed=fav_f,gate=fav_g,holdout=TEST,dev=pack(d),
            recommendation_gate='strong-group average improves by >1 cm over immediate and every group has no new reversal, timeout or warnings; use simpler fixed delay unless gate improves useful progress or start latency'),indent=2))
        print('dev',[(a,summary(rows)) for a,rows in d.items()],flush=True)
        print('frozen',fav_f,fav_g,flush=True)
        r=run(ex,TEST,[immediate,fav_f,fav_g,idle])
    m=[i for i,x in enumerate(TEST) if x[1][1]==-.225]
    bands={str(a):{label:summary([rows[i] for i,u in enumerate(TEST) if u[1][1]==b]) for label,b in
      [('none',0.),('mild',-.157),('mid',-.192),('strong',-.225)]} for a,rows in r.items()}
    # Strong-group paired advancement, subtract the natural same-case passive recovery.
    s={str(a):[round(rows[i]['dx']-r[idle][i]['dx'],4) for i in m] for a,rows in r.items()}
    (O/'report.json').write_text(json.dumps(dict(fixed=fav_f,gate=fav_g,test=pack(r),by_strength=bands,net_of_idle_strong=s),indent=2))
    for a,x in r.items():print('heldout',a,summary(x),'strong',bands[str(a)]['strong'],'net idle',s[str(a)],flush=True)
if __name__=='__main__':main()
