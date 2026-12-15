"""Timed steering bursts. Control uses only direction and time; pose is evaluation only."""
from pathlib import Path
import itertools,json,concurrent.futures as cf
import numpy as np
import straight_opt as g
import startup_opt as s
O=Path('turn_wsl_20261202')
DEV=[(.35,.65),(.18,.42),(.28,.83),(.44,.49),(.55,.89),(.65,1.02)]
TEST=[(.171,.438),(.208,.724),(.253,.912),(.319,.582),(.371,.814),(.407,.475),
      (.459,.666),(.497,.946),(.543,.541),(.582,.826),(.631,.696),(.682,.974)]
assert not set(DEV)&set(TEST)
g.simulate.__globals__['N']=round(6.4/s.DT)
def job(a):
    env,p=a
    return dict(env=env,params=p)|g.simulate(*s.setup((env,(0.,0.))),('fixed',0.,0.),p)
def run(ex,ps,es):
    out=list(ex.map(job,itertools.product(es,ps),chunksize=1))
    return {p:[r for r in out if r['params']==p] for p in ps}
def stat(rows,d):
    y=[r['end_yaw']*d for r in rows]
    radii=[np.hypot(r['dx'],r['end_ct']) for r in rows]
    return dict(n=len(y),desired=sum(a>=15 for a in y),reverse=sum(a<=-10 for a in y),
       positionswing=int(sum(a>=15 and rad<=2 for a,rad in zip(y,radii))),
       yaw_median=float(np.median(y))*d,signed_p25=float(np.quantile(y,.25)),
       angle_min=float(min(r['end_yaw'] for r in rows)),angle_max=float(max(r['end_yaw'] for r in rows)),
       med_travel=float(np.median(radii)),warnings=sum(r['warnings'] for r in rows),
       steep=sum(r['max_tilt']>65 for r in rows))
def rank(rows,d):
    x=stat(rows,d);return (-x['warnings'],-x['steep'],-x['reverse'],x['desired'],x['signed_p25'])
def main():
    B=g.BASE
    variants=[B]+[(.72,.38,t,p,0.) for t,p in itertools.product((-.12,-.08,-.04,0.,.04,.08,.12),(-.05,0.,.05)) if t or p]
    variants +=[(a,.43,t,0.,0.) for a,t in itertools.product((.54,.63),(-.15,-.08,.08,.15))]
    with cf.ProcessPoolExecutor(max_workers=4) as ex:
        screen=run(ex,variants,DEV[:3])
        fs={d:sorted(variants[1:],key=lambda p:rank(screen[p],d),reverse=True)[:5] for d in (1,-1)}
        dev=run(ex,list(dict.fromkeys([B]+fs[1]+fs[-1])),DEV)
        win={d:max(fs[d],key=lambda p:rank(dev[p],d)) for d in (1,-1)}
        (O/'freeze.json').write_text(json.dumps(dict(left=win[1],right=win[-1],holdout=TEST,
            results=[dict(params=p,rows=r) for p,r in dev.items()],screen=[dict(params=p,rows=r) for p,r in screen.items()],
            definition='sign correct and magnitude >=15 degrees; wrong turn if <= -10 degrees; pivot if final planar translation <=2 cm'),indent=2))
        print('frozen',[(d,p,stat(dev[p],d)) for d,p in win.items()],flush=True)
        compare=run(ex,list(dict.fromkeys([B,win[1],win[-1]])),TEST)
    result={name:dict(params=p,stats=stat(compare[p],d),rows=compare[p])
      for name,d,p in [('left',1,win[1]),('right',-1,win[-1]),('baseline',1,B)]}
    (O/'report.json').write_text(json.dumps(result,indent=2))
    for k,r in result.items():print(k,r['params'],r['stats'],flush=True)
if __name__=='__main__':main()
