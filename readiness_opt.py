"""Readiness only: observe passive dynamics and compare two immutable start rules."""
import concurrent.futures as cf
import itertools,json,math
from pathlib import Path
import numpy as np
import startup_opt as s
O=Path('readiness_wsl_20261202')
RATE=.30; A=math.cos(math.radians(35)); T=.80
OUT=np.array([0.,-1.,0.])
TEST=list(itertools.product([(.175,.57),(.255,.77),(.375,.53),(.455,.99),(.565,.81),(.635,.66)],
 [(.01,0.),(-.019,-.173),(.035,-.205),(-.025,-.238)]))
assert set(TEST).isdisjoint(s.TEST+s.DEV)
def contacts(m,d):
    z=s.c.mj.MjData(m);z.qpos[:]=d.qpos;z.qvel[:]=d.qvel;z.ctrl[:]=d.ctrl;z.act[:]=d.act
    s.c.mj.mj_forward(m,z)
    f=m.geom('floor').id
    return sorted({m.body(int(m.geom_bodyid[c.geom2 if c.geom1==f else c.geom1])).name
      for c in z.contact if f in (c.geom1,c.geom2)})
def job(case):
    m,b,q,state=s.setup(case)
    d=s.c.mj.MjData(m);s.c.mj.mj_setState(m,d,state,s.STATE)
    down=m.opt.gravity/np.linalg.norm(m.opt.gravity)
    start=[None,None]; ns=[0,0]; trace=[]
    mat=np.zeros(9)
    stop=round(1.5/s.DT)
    for i in range(stop+1):
        if i%5==0:
            t=i*s.DT;s.c.mj.mju_quat2Mat(mat,d.qpos[3:7])
            g=float((mat.reshape(3,3)@OUT)@down);w=float(np.linalg.norm(d.qvel[3:6]))
            trace.append([t,g,w]); valid=[w<=RATE,w<=RATE and g>=A]
            if t<=T+1e-10:
                for j in range(2):
                    ns[j]=ns[j]+1 if valid[j] else 0
                    if ns[j]>=6 and start[j] is None:start[j]=[t,g,w,contacts(m,d)]
        if i<stop:s.c.mj.mj_step(m,d)
    at=trace[80]; end=trace[-1]
    status='ready' if start[1] else ('quiet_dorsal' if at[1]<-A and at[2]<=RATE else 'timeout')
    endclass='prone' if end[1]>=A else ('dorsal' if end[1]<-A else 'other')
    return dict(case=case,rate_start=start[0],joint_start=start[1],outcome=status,settled_class=endclass,
       settled_contact=contacts(m,d),warnings=int(sum(w.number for w in d.warning)),observations=trace)
def main():
    p=job(s.TEST[0]); d=job(s.TEST[3])
    assert p['rate_start'][1]>.9 and d['rate_start'][1]<-.9
    (O/'freeze.json').write_text(json.dumps(dict(rate=RATE,alignment=A,sample_s=.01,dwell_s=.05,timeout=T,
       known_prone=p['rate_start'],known_dorsal=d['rate_start'],new_cases=TEST),indent=2))
    with cf.ProcessPoolExecutor(max_workers=4) as ex: rows=list(ex.map(job,TEST,chunksize=1))
    assert not any(r['warnings'] for r in rows)
    for x in rows:
        print(x['case'],x['settled_class'],x['outcome'],*[round(r[0],2) if r else None for r in (x['rate_start'],x['joint_start'])])
    print('n, rate start, joint start',[(g,sum(r['settled_class']==g for r in rows),
       sum(r['settled_class']==g and r['rate_start'] is not None for r in rows),
       sum(r['settled_class']==g and r['joint_start'] is not None for r in rows)) for g in ('prone','dorsal','other')])
    print('prone added wait',[round(r['joint_start'][0]-r['rate_start'][0],2) for r in rows
        if r['settled_class']=='prone' and r['joint_start'] and r['rate_start']])
    (O/'report.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
