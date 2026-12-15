"""Repeat frozen gaits at zero and 50 g; no hardware interfaces."""
import json,inspect,concurrent.futures as cf,itertools
from pathlib import Path
import numpy as np
import fine_replay as f
import thumb_opt as g
import startup_opt as s

O=Path('payload_wsl_20261202')
CFG=json.loads(Path('turn_wsl_20261202/motion_primitives.json').read_text())['motions']
ENV=[(.171,.438),(.208,.724),(.253,.912),(.319,.582),(.371,.814),(.407,.475),
      (.459,.666),(.497,.946),(.543,.541),(.582,.826),(.631,.696),(.682,.974)]
source=inspect.getsource(f.model)
assert source.count("p,f,.3,.05,'capsule'")==1
source=source.replace("p,f,.3,.05,'capsule'","p,f,.3,PAYLOAD,'capsule'")
scope=dict(vars(f));exec(source,scope)
models={}
def run(a):
    env,mass,name=a
    key=(env,mass)
    if key not in models:
        scope['PAYLOAD']=mass
        model,counts=scope['model']('fine_all',*env)
        assert counts==[81,175] and model.nq==18 and model.nu==6
        assert abs(float(model.body_mass.sum())-(.379+mass))<1e-10
        models[key]=model
    s.h.CACHE[env]=models[key]
    job=CFG[name]; seconds=job['duration_s'] or 12.8
    g.simulate.__globals__['N']=round(seconds/s.DT)
    r=g.simulate(*s.setup((env,(0.,0.))),('fixed',0.,0.),tuple(job['params']))
    return dict(friction=env,mass=mass,motion=name,seconds=seconds)|r
def stats(r,name):
    yaw=[x['end_yaw'] for x in r];d=[x['dx'] for x in r]
    return dict(yaw_median=float(np.median(yaw)),yaw_range=[min(yaw),max(yaw)], advance_mean=float(np.mean(d)),
      advance_worst=min(d),advance_pos=int(sum(x>0 for x in d)),peak_lateral_median=float(np.median([x['peak_ct'] for x in r])),
      direction_ok=sum((1 if name=='turn_left' else -1)*a>=15 for a in yaw) if name!='forward' else None,
      warnings=sum(x['warnings'] for x in r),tilt_over65=sum(x['max_tilt']>65 for x in r))
def main():
    with cf.ProcessPoolExecutor(max_workers=4) as ex:
        rows=list(ex.map(run,itertools.product(ENV,(.05,0.),CFG),chunksize=1))
    # 50 g turning cases match the original frozen experiment.
    old=json.loads(Path('turn_wsl_20261202/report.json').read_text())
    for name in ('turn_left','turn_right'):
        ref=old['diverse_'+name.split('_')[1]]['rows']
        match=[x for x in rows if x['motion']==name and x['mass']==.05]
        assert all(a['end_yaw']==b['end_yaw'] and a['dx']==b['dx'] and a['end_ct']==b['end_ct'] for a,b in zip(ref,match))
    summaries={}
    for m in CFG:
        for w in (.05,0.):
            q=stats([r for r in rows if r['mass']==w and r['motion']==m],m)
            summaries[f'{m}/{w}']=q;print(m,w,q,flush=True)
    (O/'report.json').write_text(json.dumps(dict(conditions=ENV,rows=rows,summary=summaries),indent=2))
if __name__=='__main__':main()
