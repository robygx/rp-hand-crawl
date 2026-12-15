"""Try a phase-consistent, cycle-rate heading controller; leave heading_opt and v0.3 untouched."""
import concurrent.futures as cf
import json,itertools,math
from pathlib import Path
import numpy as np
import heading_opt as h
from gait_opt import TRAIN, HOLDOUT
OLD=h.build_instrumented_replay
OUT=Path('optimization_wsl_v04_20261202')
TEST=[(.185,.55,6,-2),(.215,.84,-6,2),(.245,.98,2,-6),(.275,.55,-2,6),
      (.315,.85,0,8),(.365,.47,0,-8),(.415,.68,8,0),(.455,.85,-8,0),
      (.485,.41,5,-5),(.515,.84,-5,5),(.575,.58,5,7),(.595,.92,-5,-7),
      (.625,.4,7,5),(.645,.7,-7,-5),(.665,.82,6,6),(.685,1.02,-6,-6)]
assert not set(TEST)&(set(h.TEST)|set(h.TEST03)|set(h.DEV4)|set(TRAIN)|set(HOLDOUT))
# Use the same integration and measurement code; switch feedback sampling only.
def get_replay():
    import inspect
    src=inspect.getsource(OLD).replace('def build_instrumented_replay():','def build():')
    src=src.replace('if gain and i % 10 == 0:', 'if gain and i % steps == 0:').replace('heading+= (1-math.exp(-10*DT/.12))*(h-heading)','heading=h')
    src=src.replace("da=float(np.clip(trim-gain*heading,-CAP,CAP))","da=float(np.clip(-gain*math.copysign(max(0.,abs(heading)-trim),heading),-CAP,CAP))")
    src=src.replace("'CAP':CAP","'CAP':.035")
    scope=dict(vars(h));exec(src,scope)
    return scope['build']()
h.replay=get_replay()
def dist(r): return r['wrist_forward_cm']
def passes(x,y):
    return y['warnings']==0 and y['reversals']==0 and y['pass_n']>=x['pass_n'] and y['mean_speed']>=.90*x['mean_speed'] and y['low_distance']>=x['low_distance']-.10 and y['median_abs_yaw']<=.80*x['median_abs_yaw'] and y['yaw90']<=.80*x['yaw90']
def main():
    z=(0.,0.)
    # trim argument means deadband in radians in this version.
    picks=[z]+[(b,-k) for b,k in itertools.product((0.,math.radians(2)),(.08,.16,.28,.42))]
    with cf.ProcessPoolExecutor(max_workers=4) as ex:
        r=h.evaluate(ex,h.V03,h.DEV4,picks)
        b=h.stats(r[z]); scores={s:h.stats(x) for s,x in r.items()}
        ranked=sorted(picks[1:],key=lambda s:(passes(b,scores[s]),h.ranking(scores[s],b)),reverse=True)
        chosen=ranked[0]
        # Freeze best nonzero diagnostic even if it is ineligible for promotion.
        eligible=passes(b,scores[chosen])
        h.dump('cycle_freeze.json',dict(candidate=chosen,dev_gate=eligible,heldout=TEST,dev=h.packed(r),
            policy='Sample end-of-cycle yaw at fixed phase. Hold trim for next cycle. Cap +/- .035 rad.'))
        print('cycle development',[(s, scores[s]['pass_n'],scores[s]['reversals'],round(scores[s]['mean_speed'],3),round(scores[s]['median_abs_yaw'],2),round(scores[s]['yaw90'],2)) for s in picks],flush=True)
        print('frozen cycle-rate',chosen,'eligible',eligible,flush=True)
        cases=h.evaluate(ex,h.V03,TEST,[z,chosen])
    x,y=map(h.stats,cases.values())
    out=dict(candidate=chosen,eligible=eligible,passes_holdout=passes(x,y),promoted=eligible and passes(x,y),
        test=h.packed(cases), paired_delta_cm=[dist(d)-dist(a) for a,d in zip(cases[z],cases[chosen])])
    h.dump('cycle_report.json',out)
    print('cycle test baseline',x,'candidate',y,'promoted',out['promoted'],flush=True)
if __name__=='__main__':main()
