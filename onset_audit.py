"""Preserve default gait. Attribute cross-track motion and audit actual simulated onset."""
import concurrent.futures as cf
import inspect,itertools,json
from pathlib import Path
import numpy as np
import crawl as c
import heading_opt as h
import cycle_heading_opt as ch

O=Path('onset_wsl_20261202')
def yaw_xy(q):
    w,x,y,z=q
    v=np.array([2*(x*z+w*y),2*(y*z-w*x)])
    return -v/np.linalg.norm(v) # Wrist-first, opposite the palm's local +z.

def onset(m,d,palm_id,torque):
    before=h.pose(d.qpos[3:7])
    n=round(.080/c.DT)
    if torque is not None:
        vals=np.asarray(torque)
        for i in range(n):
            d.xfrc_applied[palm_id,3:]=vals*np.sin(np.pi*(i+.5)/n)
            c.mj.mj_step(m,d)
        d.xfrc_applied[palm_id,:]=0
    # Measure current contacts at exact qpos, without advancing or recomputing the live solver.
    if torque is None: return {}
    probe=c.mj.MjData(m)
    probe.qpos[:]=d.qpos;probe.qvel[:]=d.qvel; probe.ctrl[:]=d.ctrl; probe.act[:]=d.act
    c.mj.mj_forward(m,probe)
    floor=m.geom('floor').id
    pairs=[(k,int(x.geom2 if x.geom1==floor else x.geom1),float(x.dist))
           for k,x in enumerate(probe.contact) if floor in (x.geom1,x.geom2)]
    nrm=np.zeros(6); total=0.; palm=0.
    for k,g,_ in pairs:
        c.mj.mj_contactForce(m,probe,k,nrm);total+=nrm[0]
        if m.geom_bodyid[g]==palm_id:palm+=nrm[0]
    return dict(pre_rpy=before, qpos=d.qpos.tolist(),qvel=d.qvel.tolist(), onset_rpy=h.pose(d.qpos[3:7]),
                floor_contacts=len(pairs),palm_contacts=int(sum(m.geom_bodyid[g]==palm_id for _,g,_ in pairs)),
                min_floor_dist_m=min((d for _,_,d in pairs),default=None),contact_probe_n=total,palm_probe_n=palm,
                no_applied_force=not np.any(d.xfrc_applied))

def instrument():
    src=inspect.getsource(c.run)
    def rep(a,b):
        nonlocal src
        assert src.count(a)==1,a
        src=src.replace(a,b)
    rep('trace=False):', 'trace=False, trim=0., gain=0., torque=None):')
    rep('    start=d.qpos[:3].copy()', '    meta=onset(m,d,palm_id,torque); start=d.qpos[:3].copy()')
    rep('    for i in range(steps*cycles):', '    heading=0.; samples=[np.r_[d.qpos[:2],d.qpos[3:7]]]\n    for i in range(steps*cycles):')
    rep('            d.ctrl[2:]=np.minimum(q[2:]+amp*curl,m.actuator_ctrlrange[2:,1])',
        '            if gain and i % steps == 0:\n'
        '                fnow=d.xmat[palm_id].reshape(3,3)[:2,2]\n'
        '                heading=math.atan2(fnow@side,fnow@fwd)\n'
        '            da=float(np.clip(-gain*math.copysign(max(0.,abs(heading)-trim),heading),-.035,.035)) if (trim or gain) else 0.\n'
        '            a=amp+da*SIDE if da else amp\n'
        '            d.ctrl[2:]=np.minimum(q[2:]+a*curl,m.actuator_ctrlrange[2:,1])')
    rep('        zm=d.xmat','        samples.append(np.r_[d.qpos[:2],d.qpos[3:7]])\n        zm=d.xmat')
    rep('return dict(strategy=', 'return dict(kinematic_onset=meta,strategy=')
    rep('))), rows', '))), np.asarray(samples)')
    scope=dict(vars(c),onset=onset,SIDE=h.SIDE)
    exec(src,scope)
    return scope['run']
run=instrument()

def run_one(x):
    env,setting,torque,idle=x
    p,f,rx,ry=env
    if (p,f) not in h.CACHE:h.CACHE[p,f]=h.model('fine_all',p,f)[0]
    m=h.CACHE[p,f]; a,d,t,ph,gr=h.V03
    r,raw=run(m,'hold' if idle else 'alternate',a,d,[0.,.5,0.,.5],period=t,cycles=8,rot_x=rx,rot_y=ry,trim=setting[0],gain=setting[1],torque=torque)
    disp=np.diff(raw[:,:2],axis=0)
    fwd=np.array([yaw_xy(q) for q in raw[:,2:]])
    axis0=fwd[0]; side0=np.array([-axis0[1],axis0[0]])
    fw=(fwd[1:]+fwd[:-1]);fw/=np.linalg.norm(fw,axis=1)[:,None]
    sd=fw[:,::-1]*[-1.,1.]
    a=np.sum(disp*fw,axis=1)*(fw@side0)*100
    b=np.sum(disp*sd,axis=1)*(sd@side0)*100
    ct=(disp@side0)*100
    assert np.max(np.abs(ct-a-b))<1e-10
    peak=float(np.max(np.abs(np.cumsum(ct))))
    k=round(t/c.DT)
    out=dict(env=env,setting=setting,torque=torque,idle=idle,peak_cm=peak,end_cm=float(ct.sum()),
             axis_forward_cm=float((disp@axis0).sum()*100),terms_first_cm=[float(a[:k].sum()),float(b[:k].sum())],
             terms_later_cm=[float(a[k:].sum()),float(b[k:].sum())], terms_total_cm=[float(a.sum()),float(b.sum())],
             term_activity_cm=[float(np.abs(a).sum()),float(np.abs(b).sum())])|r
    return out,raw

def main():
    O.mkdir(exist_ok=True)
    frozen=json.loads((ch.OUT/'cycle_report.json').read_text())
    z=(0.,0.); v=tuple(frozen['candidate'])
    traces=[(env,s,None,False) for s,env in itertools.product((z,v),ch.TEST)]
    terrain=[(.35,.65,0,0),(.24,.51,0,0),(.55,.89,0,0)]
    probes=[(0.,0.,0.)]+[(g,0.,0.) for g in (-.22,-.14,.14,.22)]+[(0.,g,0.) for g in (-.22,-.14,.14,.22)]
    jobs=[(env,z,p,idle) for env,p,idle in itertools.product(terrain,probes,(False,True))]
    with cf.ProcessPoolExecutor(max_workers=4) as ex:
        all_results=list(ex.map(run_one,traces+jobs,chunksize=1))
    rows=[r for r,_ in all_results]; raw=[r for _,r in all_results]
    n=len(ch.TEST)
    for block,old in zip((rows[:n],rows[n:2*n]),frozen['test']):
        for a,b in zip(block,old['rows']):
            for k in ('forward_cm','side_cm','yaw_change_deg','cycle_cm','warnings'):
                assert a[k]==b[k], (k,a[k],b[k])
    chosen=rows[2*n:]
    for a,b in zip(chosen[::2],chosen[1::2]):
        assert a['kinematic_onset']==b['kinematic_onset']
        assert a['kinematic_onset']['no_applied_force']
    (O/'report.json').write_text(json.dumps(dict(trace=rows[:2*n],onset=chosen,dt=c.DT,
        terms=['body-forward while misaligned','body-side translation'],start_count=len(jobs)//2),indent=2))
    np.savez_compressed(O/'states.npz',rows=np.stack(raw))
    for offset in (0,n):
        block=rows[offset:offset+n]
        vals=np.array([[abs(r['end_cm']),r['peak_cm'],*np.abs(r['terms_total_cm']),*r['term_activity_cm']] for r in block])
        print('cross-track stats',np.round(np.median(vals,axis=0),4),flush=True)
    a0=rows[:n]; a1=rows[n:2*n]
    print('peak worsened',sum(b['peak_cm']>a['peak_cm'] for a,b in zip(a0,a1)),flush=True)
    for a,b in zip(chosen[::2],chosen[1::2]):
        o=a['kinematic_onset']
        print('onset',str(a['env'][:2]),str(a['torque']),np.round(np.array(o['onset_rpy'])-o['pre_rpy'],2),o['floor_contacts'],o['palm_contacts'],round(np.linalg.norm(o['qvel'][:6]),3),round(a['axis_forward_cm'],2),round(b['axis_forward_cm'],2),a['warnings'],b['warnings'],flush=True)
if __name__=='__main__':main()
