"""Read-only observation of the passive hold before the first active startup command."""
import json
import numpy as np
import startup_opt as s
import heading_opt as h
from onset_audit import onset
def main():
    r=json.loads((s.O/'report.json').read_text())
    rows=r['test'][2]['rows']; traces=[]
    for row in rows:
        m,b,q,state=s.setup(row['case'])
        d=s.c.mj.MjData(m);s.c.mj.mj_setState(m,d,state,s.STATE)
        zero=h.pose(d.qpos[3:7])
        for _ in range(round(row['ready_s']/s.DT)): s.c.mj.mj_step(m,d)
        hold=onset(m,d,b,None)
        p=s.c.mj.MjData(m);p.qpos[:]=d.qpos;p.qvel[:]=d.qvel;p.ctrl[:]=d.ctrl
        s.c.mj.mj_forward(m,p)
        floor=m.geom('floor').id
        ids=sorted({int(x.geom2 if x.geom1==floor else x.geom1) for x in p.contact if floor in (x.geom1,x.geom2)})
        names=sorted({m.body(int(m.geom_bodyid[i])).name for i in ids})
        z=dict(case=row['case'],release=zero,ready=h.pose(d.qpos[3:7]),rate=float(np.linalg.norm(d.qvel[3:6])),
            release_rate=row['release_rate'],dx=row['dx'],speed6=row['active6'],bodies=names)
        assert abs(z['rate']-row['ready_rate'])<1e-12
        traces.append(z)
        print(row['case'],np.round(z['release'],1),np.round(z['ready'],1),float(row['ready_s']),names)
    (s.O/'readiness_pose.json').write_text(json.dumps(traces,indent=2))
if __name__=='__main__':main()
