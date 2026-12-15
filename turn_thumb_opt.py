"""Screen turning using the alternate topology and thumb-augmented families."""
import json,itertools,concurrent.futures as cf
import numpy as np
import turn_opt as t
import straight_opt as straight
import thumb_opt as g
import startup_opt as s
O=t.O
g.simulate.__globals__['N']=round(6.4/s.DT)
def job(arg):
    case,p=arg
    return dict(env=case,params=p)|g.simulate(*s.setup((case,(0.,0.))),('fixed',0.,0.),p)
def run(ex,ps,es):
    out=list(ex.map(job,itertools.product(es,ps),chunksize=1))
    return {p:[r for r in out if r['params']==p] for p in ps}
def main():
    path=g.O/'freeze.json'; c=json.loads(path.read_text())
    rr=c['screen']
    # Diverse initial library: signed yaw on existing screening runs, never fresh turn-test conditions.
    picks=[g.BASE]+[tuple(x['params']) for a in (-1,1) for x in sorted(rr,key=lambda r:a*np.median([z['end_yaw'] for z in r['rows']]),reverse=True)[:13]]
    picks=list(dict.fromkeys(picks))
    old=json.loads((O/'freeze.json').read_text())
    simple=[straight.BASE,tuple(old['left']),tuple(old['right'])]
    with cf.ProcessPoolExecutor(max_workers=4) as ex:
        dev=run(ex,picks,t.DEV)
        sel={d:max(picks[1:],key=lambda p:t.rank(dev[p],d)) for d in (1,-1)}
        (O/'thumb_turn_freeze.json').write_text(json.dumps(dict(left=sel[1],right=sel[-1],holdout=t.TEST,
            dev=[dict(p=p,rows=r) for p,r in dev.items()]),indent=2))
        print('diverse dev',[(d,p,t.stat(dev[p],d)) for d,p in sel.items()],flush=True)
        a=t.run(ex,simple,t.TEST)
        b=run(ex,list(dict.fromkeys(sel.values())),t.TEST)
    out={}
    for key,p,d,rs in [('baseline',simple[0],1,a),('simple_left',simple[1],1,a),('simple_right',simple[2],-1,a),
                       ('diverse_left',sel[1],1,b),('diverse_right',sel[-1],-1,b)]:
        out[key]=dict(params=p,stats=t.stat(rs[p],d),rows=rs[p])
        print(key,p,out[key]['stats'],flush=True)
    (O/'report.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
