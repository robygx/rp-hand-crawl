"""Select for directional reliability; v0.2 holdout is now development only."""
from pathlib import Path
import itertools, json, concurrent.futures as cf
import numpy as np
from gait_opt import BASE,CTRL,TRAIN,HOLDOUT,evaluate,summary
OUT=Path('optimization_wsl_v03_20261202')
old=json.loads(Path('optimization_wsl_20261202/report.json').read_text())
FAST=tuple(old['winner'])
DEV=[TRAIN[0],HOLDOUT[2],HOLDOUT[3],HOLDOUT[5],HOLDOUT[7],HOLDOUT[8],HOLDOUT[10],HOLDOUT[11]]
SCREEN=[DEV[i] for i in (0,3,5)]
# Fixed before any v0.3 scoring. None is a v0.2 or v0.3 development condition.
TEST=[(.18,.42,6,4),(.18,.78,-6,4),(.23,.95,4,-6),(.28,.58,-4,-6),
      (.32,.82,0,9),(.38,.48,0,-9),(.43,.72,9,0),(.46,.92,-9,0),
      (.49,.40,6,-6),(.52,.78,-6,6),(.58,.55,5,8),(.58,.94,-5,-8),
      (.63,.42,8,5),(.63,.69,-8,-5),(.67,.80,4,6),(.67,1.04,-4,-6)]
def rank(rs):
    z=summary(rs); ds=[r['wrist_forward_cm'] for r in rs]
    z['material_reverse_n']=sum(d<-.15 for d in ds)
    z['q25_distance']=float(np.quantile(ds,.25))
    return z
def key(z):
    return (-z['material_reverse_n'],z['pass_n'],z['q25_distance'],z['select_score'])
def main():
    assert not (set(TEST)&(set(DEV)|set(HOLDOUT)|set(TRAIN)))
    OUT.mkdir(exist_ok=True);rng=np.random.default_rng(314159)
    grid=list(itertools.product([.4,.47,.53,.59,.66,.72],[.26,.32,.38,.44,.50,.56,.62],[.8,1.28,1.6,2.56],[.38,.44,.50,.56,.62],['cross','inner_outer']))
    neighborhood=[(.53,d,t,.5,'cross') for d,t in itertools.product([.32,.38,.44,.50], [1.28,1.6,2.56])]
    picks=list(dict.fromkeys([BASE,FAST]+neighborhood+[grid[i] for i in rng.choice(len(grid),32,replace=False)]))
    with cf.ProcessPoolExecutor(max_workers=4) as ex:
        initial=evaluate(ex,picks,SCREEN,12.8)
        ordered=sorted(picks,key=lambda p:key(rank([r for r in initial if r['parameters']==p])),reverse=True)
        finalists=list(dict.fromkeys([BASE,FAST]+ordered[:10]))
        print('screen',len(picks),'candidates; finalists',len(finalists),flush=True)
        tune=evaluate(ex,finalists,DEV,12.8)
        ranks=sorted([(rank([r for r in tune if r['parameters']==p]),p) for p in finalists],key=lambda x:key(x[0]),reverse=True)
        winner=ranks[0][1]
        (OUT/'frozen_candidate.json').write_text(json.dumps({'baseline':BASE,'fast':FAST,'winner':winner,'ranks':ranks},indent=2))
        print('selected robust',winner,ranks[0][0],flush=True)
        test=evaluate(ex,[BASE,FAST,winner,CTRL],TEST,12.8)
        ext=evaluate(ex,[BASE,winner],[TRAIN[0],TEST[2],TEST[13]],38.4)
    sm={name:rank(test[len(TEST)*i:len(TEST)*(i+1)]) for i,name in enumerate(['baseline','fast','robust','idle'])}
    print('test summary',json.dumps(sm,ensure_ascii=True),flush=True)
    n=len(TEST); b=test[:n]; w=test[2*n:3*n]; paired=[x['wrist_forward_cm']-y['wrist_forward_cm'] for x,y in zip(w,b)]
    result={'winner':winner,'baseline':BASE,'fast':FAST,'initial':initial,'tune':tune,'ranks':ranks,
            'test':test,'ext':ext,'test_summary':sm,'wins':sum(x>1e-5 for x in paired),'median_paired_delta':float(np.median(paired))}
    assert all(not r['warnings'] for r in test+ext)
    (OUT/'report.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__': main()
