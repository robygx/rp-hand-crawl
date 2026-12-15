"""Clock-only gait search. Simulator body pose is only used for scoring."""
from pathlib import Path
import itertools,inspect,json,concurrent.futures as cf
import numpy as np
import startup_opt as s
O=Path('straight_wsl_20261202')
BASE=(.72,.38,0.,0.,0.)
DEV=[(.35,.65),(.175,.57),(.565,.81),(.18,.42),(.23,.95),(.38,.48),(.49,.4),(.67,1.04)]
TEST=[(.161,.432),(.196,.731),(.222,.905),(.262,.592),(.299,.818),(.344,.493),(.387,.688),(.426,.941),
      (.467,.413),(.503,.783),(.547,.556),(.568,.982),(.613,.469),(.647,.735),(.663,.875),(.697,1.051)]
assert not set(DEV)&set(TEST)
def controller(i,cycle,p,q,hi):
    # Offsets differ between left and right or between outer and inner fingers.
    amp,duty,trim,ph,inner=p
    phase=((i%cycle)/cycle+np.array([ph,.5-ph,-ph,.5+ph])+inner*np.array([1.,-1.,-1.,1.]))%1.
    c=np.where(phase<duty,phase/duty,(1-phase)/(1-duty))
    c=.5-.5*np.cos(np.pi*c)
    a=amp+trim*np.array([1,1,-1,-1]) if trim else amp
    return np.minimum(q[2:]+a*c,hi)
assert len(inspect.getsource(s.simulate).split('            phase='))==2
def build():
    src=inspect.getsource(s.simulate)
    src=src.replace('policy):','policy,params):',1)
    i=src.index('            phase=')
    j=src.index('\n        else:d.ctrl',i)
    src=src[:i]+'            d.ctrl[2:]=controller(i-start,cycle,params,q,m.actuator_ctrlrange[2:,1])'+src[j:]
    scope=dict(vars(s),controller=controller);exec(src,scope)
    return scope['simulate']
simulate=build()
def job(a):
    env,p=a
    return dict(env=env,params=p)|simulate(*s.setup((env,(0.,0.))),('fixed',0.,0.),p)
def check(z):
    return not z['warnings'] and z['max_tilt']<=65 and z['dx']>1 and abs(z['end_ct'])<=max(1.,.35*z['dx']) and abs(z['end_yaw'])<=20
def metrics(rs):
    return dict(n=len(rs),pass_n=sum(check(r) for r in rs),mean_dx=float(np.mean([r['dx'] for r in rs])),
      worst_dx=min(r['dx'] for r in rs),reverse=sum(r['dx']<-.15 for r in rs),warnings=sum(r['warnings'] for r in rs),
      peak=float(np.median([r['peak_ct'] for r in rs])),peak90=float(np.quantile([r['peak_ct'] for r in rs],.9)),
      end=float(np.median([abs(r['end_ct']) for r in rs])),yaw=float(np.median([abs(r['end_yaw']) for r in rs])))
def key(a,b):
    return (-a['warnings'],-a['reverse'],a['mean_dx']>=.95*b['mean_dx'],
      a['pass_n']>=b['pass_n'],a['worst_dx']>=b['worst_dx']-.12,-a['peak']-.50*a['peak90']-.35*a['end'])
def run(ex,ps,es):
    rs=list(ex.map(job,itertools.product(es,ps),chunksize=1))
    return {p:[r for r in rs if r['params']==p] for p in ps}
def pack(a):
    return [dict(params=p,metrics=metrics(r),rows=r) for p,r in a.items()]
def promote(x,y):
    return (not y['warnings'] and not y['reverse'] and y['mean_dx']>=.95*x['mean_dx']
      and y['pass_n']>=x['pass_n'] and y['worst_dx']>=x['worst_dx']-.12
      and y['peak']<=.85*x['peak'] and y['peak90']<=1.02*x['peak90'] and y['end']<=x['end'])
def main():
    O.mkdir(exist_ok=True)
    v=s.setup((DEV[0],(0.,0.)));ref=s.simulate(*v,('fixed',0.,0.))
    assert ref==simulate(*v,('fixed',0.,0.),BASE)
    rng=np.random.default_rng(26012026)
    variants=[BASE]+[(.72,.38,0.,a,b) for a,b in itertools.product((-.04,0.,.04),(-.04,0.,.04)) if a or b]
    variants += [(.72,.38,x,0.,0.) for x in (-.025,.025,-.012,.012)]
    pool=list(itertools.product((.62,.68,.72,.76,.8),(.32,.36,.38,.42,.46),
       (-.018,0.,.018),(-.03,0.,.03),(-.03,0.,.03)))
    variants=list(dict.fromkeys(variants+[pool[i] for i in rng.choice(len(pool),24,replace=False)]))
    with cf.ProcessPoolExecutor(max_workers=4) as ex:
        short=run(ex,variants,DEV[:3])
        b=metrics(short[BASE])
        finalists=[BASE]+sorted([p for p in variants if p!=BASE],key=lambda p:key(metrics(short[p]),b),reverse=True)[:8]
        print('screened',len(variants),'finalists',finalists,flush=True)
        dev=run(ex,finalists,DEV)
        b=metrics(dev[BASE])
        p=max(finalists[1:],key=lambda p:key(metrics(dev[p]),b))
        d=metrics(dev[p]); eligible=promote(b,d)
        (O/'freeze.json').write_text(json.dumps(dict(base=BASE,candidate=p,dev_gate=eligible,holdout=TEST,screen=pack(short),dev=pack(dev)),indent=2))
        print('frozen',p,'dev baseline',b,'candidate',d,eligible,flush=True)
        test=run(ex,[BASE,p],TEST)
    x,y=(metrics(q) for q in test.values())
    out=dict(candidate=p,promote=eligible and promote(x,y),holdout_gate=promote(x,y),test=pack(test),
       paired_dx=[b['dx']-a['dx'] for a,b in zip(test[BASE],test[p])])
    (O/'report.json').write_text(json.dumps(out,indent=2))
    print('test',x,y,'promote',out['promote'],flush=True)
if __name__=='__main__':main()
