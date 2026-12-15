"""Explore distinct timing patterns and thumb use without sensor inputs."""
from pathlib import Path
import inspect,itertools,concurrent.futures as cf,json
import numpy as np
import startup_opt as s
from straight_opt import metrics
O=Path('thumb_wsl_20261202')
DEV=[(.35,.65),(.18,.42),(.27,.82),(.53,.56),(.64,.96),(.38,.48),(.49,.4),(.67,1.04)]
TEST=[(.165,.465),(.204,.747),(.231,.887),(.273,.610),(.305,.846),(.348,.512),(.398,.659),(.434,.963),
      (.472,.432),(.506,.801),(.549,.576),(.579,.961),(.618,.485),(.649,.759),(.671,.891),(.702,1.023)]
assert not set(DEV)&set(TEST)
GROUP={'cross':(0,.5,0,.5),'wave':(0,.25,.5,.75),'revwave':(.75,.5,.25,0),'pairs':(0,0,.5,.5),
       'outer':(0,.5,.5,0),'sync':(0,0,0,0),'thumb_only':(0,.5,0,.5)}
BASE=('cross',.72,.38,0.,0.,0.,0.,0.,0.)
# group amplitude duty thumb-neutral deltas, then two cyclic amplitudes, phase and inter-axis shift
def controller(i,cycle,p,q,lohi):
    name,amp,duty,n1,n2,a1,a2,ph,shift=p
    t=(i%cycle)/cycle
    ph4=(t+np.asarray(GROUP[name]))%1.
    cv=np.where(ph4<duty,ph4/duty,(1-ph4)/(1-duty))
    cv=.5-.5*np.cos(np.pi*cv)
    v=q.copy();v[2:]=np.minimum(q[2:]+amp*cv,lohi[2:,1])
    if n1 or n2 or a1 or a2:
        tp=2*np.pi*(t+ph)
        ramp=min(i/160,1.)
        ramp=.5-.5*np.cos(np.pi*ramp)
        v[:2]=np.clip(q[:2]+ramp*np.array([n1+a1*np.sin(tp),n2+a2*np.sin(tp+2*np.pi*shift)]),lohi[:2,0],lohi[:2,1])
    return v
def contacts(m,b,d,forward,f,mask):
    fn=0.; fx=0.; hit=False;g=m.geom('floor').id
    for i,c in enumerate(d.contact):
        if c.geom1==g and mask[c.geom2]: sign=1.
        elif c.geom2==g and mask[c.geom1]: sign=-1.
        else: continue
        s.c.mj.mj_contactForce(m,d,i,f)
        fn+=float(f[0]);hit|=(f[0]>.05)
        fx+=float((c.frame.reshape(3,3).T@f[:3]*sign)[:2]@forward)
    return fn,fx,hit
def build():
    src=inspect.getsource(s.simulate).replace('policy):','policy,p,save=False):',1)
    src=src.replace('    for i in range(N):','''    telem=[]; hist=[] if not save else [d.qpos.copy()]; f6=np.zeros(6); thumbj=[m.joint('rh_finger11').qposadr[0],m.joint('rh_finger12').qposadr[0]]
    mask=np.isin(m.geom_bodyid,[m.body('rh_finger1'+str(k)+'_link').id for k in (1,2,3)])
    for i in range(N):''',1)
    i=src.index('            phase='); j=src.index('\n        else:d.ctrl',i)
    src=src[:i]+'            d.ctrl[:]=controller(i-start,cycle,p,q,m.actuator_ctrlrange)'+src[j:]
    src=src.replace('        delta=d.qpos[:2]-root','''        if i%10==9:
            fn,fx,hit=contacts(m,b,d,forward,f6,mask)
            telem.append([fn,fx,hit,*d.qpos[thumbj],*d.ctrl[:2]])
        if save and i%20==19: hist.append(d.qpos.copy())
        delta=d.qpos[:2]-root''',1)
    src=src.replace('    return dict(dx=', '''    z=np.asarray(telem)
    return dict(thumb_contact_time=float(z[:,2].mean()),thumb_load_mean=float(z[:,0].mean()),
        thumb_forward_impulse=float(z[:,1].sum()*.02),thumb_joint_span=np.ptp(z[:,3:5],axis=0).tolist(),
        thumb_command_span=np.ptp(z[:,5:7],axis=0).tolist(),states=np.array(hist).tolist(),dx=''')
    scope=dict(vars(s),controller=controller,contacts=contacts);exec(src,scope)
    return scope['simulate']
simulate=build()
def job(a):
    p,env=a
    return dict(env=env,params=p)|simulate(*s.setup((env,(0.,0.))),('fixed',0.,0.),p)
def run(ex,ps,es):
    rr=list(ex.map(job,itertools.product(ps,es),chunksize=1))
    return {p:rr[i*len(es):(i+1)*len(es)] for i,p in enumerate(ps)}
def family(p):
    if p[0]=='thumb_only':return 'thumb_only'
    if p[5] and p[6]:return 'thumb_stroke'
    if p[5] or p[6]:return 'thumb_timed_support'
    if p[3] or p[4]:return 'thumb_fixed_support'
    if p==BASE:return 'baseline'
    return 'four_finger_pattern'
def stats(rows):
    return metrics(rows)|dict(contact_median=float(np.median([r['thumb_contact_time'] for r in rows])),
        load_median=float(np.median([r['thumb_load_mean'] for r in rows])),
        impulse_median=float(np.median([r['thumb_forward_impulse'] for r in rows])))
def rank(rows):
    t=stats(rows);return (-t['warnings'],-t['reverse'],t['pass_n'],t['worst_dx'],
                         t['mean_dx']-.6*t['peak']-.4*t['end'])
def pack(rr):return [dict(params=p,family=family(p),metrics=stats(r),rows=r) for p,r in rr.items()]
def main():
    v=s.setup((DEV[0],(0.,0.))); x=s.simulate(*v,('fixed',0.,0.));y=simulate(*v,('fixed',0.,0.),BASE)
    assert all(x[k]==y[k] for k in x)
    ps=[BASE]+[(k,a,d,0.,0.,0.,0.,0.,0.) for k,a,d in itertools.product(
         ('wave','revwave','pairs','outer','sync'),(.64,.76),(.36,.49))]
    ps.extend(('cross',.72,.38,n1,n2,0.,0.,0.,0.) for n1,n2 in itertools.product((0.,.35,.75),(.24,.55,.9)))
    ps.extend(('cross',.72,.38,n1,n2,a1,a2,ph,.25) for (n1,n2,a1,a2),ph in itertools.product(
         ((.30,.28,.22,0.),(.62,.46,.35,0.),(.26,.40,0.,.36),(.45,.65,0.,.48),
          (.30,.36,.22,.31),(.64,.50,.40,.44),(.37,.51,.34,-.40)),(0.,.25,.50,.75)))
    ps.extend(('thumb_only',0.,.38,n1,n2,a1,a2,0.,sh) for (n1,n2,a1,a2),sh in itertools.product(
         ((.30,.36,.22,.31),(.64,.50,.40,.44),(.37,.51,.34,.40)),(.25,-.25)))
    with cf.ProcessPoolExecutor(max_workers=4) as ex:
        screen=run(ex,ps,DEV[:3])
        groups=sorted(set(map(family,ps))-{family(BASE)})
        candidate_sets={f:sorted([p for p in ps if family(p)==f],key=lambda p:rank(screen[p]),reverse=True)[:3] for f in groups}
        picks=[BASE]+[p for a in candidate_sets.values() for p in a]
        print('screened',len(ps),'nshort',len(picks),flush=True)
        dev=run(ex,picks,DEV)
        finalists=[BASE]+[max(v,key=lambda p:rank(dev[p])) for v in candidate_sets.values()]
        # Counterfactual that holds thumb at the same mid-range setpoint, no cyclic change.
        for p in finalists[:]:
            if p[0]!='cross' or not(p[5] or p[6]):continue
            q=p[:5]+(0.,0.,0.,0.)
            if q not in finalists:finalists.append(q)
        (O/'freeze.json').write_text(json.dumps(dict(finalists=finalists,holdout=TEST,screen=pack(screen),dev=pack(dev)),indent=2))
        print('frozen',[(f,stats(dev[f])) for f in finalists if f in dev],flush=True)
        test=run(ex,finalists,TEST)
    rows=pack(test)
    (O/'report.json').write_text(json.dumps(rows,indent=2))
    for r in rows:print('test',r['family'],r['params'],r['metrics'],flush=True)
if __name__=='__main__':main()
