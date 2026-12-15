"""CPU-only free-palm RP Hand simulation. No robot interfaces."""
from pathlib import Path
import argparse, copy, csv, hashlib, json, math, subprocess
import xml.etree.ElementTree as E
import mujoco as mj
import numpy as np

HERE=Path(__file__).resolve().parent
PIN="7b7d807e52cbec23f22f36444ed3129f082d76ca"
DT=.002
DUR=1.6
CYCLES=8
OPEN=.10
PREFIX="rh_"
FORWARD=np.array([0.,-1.])
AXES=[11,12,21,31,41,51]

def make_model(repo, palm_mu, finger_mu, cap, payload, friction_geometry, stock_mass=False):
    source=repo/"mjcf/robot_hand.xml"
    src=E.parse(source).getroot()
    palm=copy.deepcopy(src.find(".//body[@name='rh_base_link']"))
    model=E.Element("mujoco",model="rp_hand_prone")
    E.SubElement(model,"compiler",angle="radian",autolimits="true",balanceinertia="true")
    opt=E.SubElement(model,"option",timestep=str(DT),integrator="implicitfast",iterations="80",solver="Newton",cone="elliptic")
    E.SubElement(opt,"flag",multiccd="enable")
    d=E.SubElement(E.SubElement(model,"default"),"default",{"class":"hand"})
    E.SubElement(d,"joint",type="hinge",damping="0.06",armature="0.0003")
    E.SubElement(d,"geom",contype="0",conaffinity="0",group="2")
    world=E.SubElement(model,"worldbody")
    E.SubElement(world,"geom",name="floor",type="plane",size="2 2 0.1",condim="4",friction="0.20 0.002 0.0001",contype="1",conaffinity="2")
    E.SubElement(world,"light",pos="0.2 -0.3 0.6",dir="0 0 -1")
    E.SubElement(world,"camera",name="overview",pos=".42 -.65 .45",xyaxes=".87 .49 0 -.24 .43 .87")
    palm.set("pos","0 0 0.04")
    palm.set("quat","0.7071067811865476 0.7071067811865475 0 0")
    world.append(palm)
    E.SubElement(palm,"freejoint",name="palm_free")
    total=sum(float(x.get("mass")) for x in palm.iter("inertial"))
    if not stock_mass:
        scale=.379/total
        for inert in palm.iter("inertial"):
            inert.set("mass",str(float(inert.get("mass"))*scale))
            inert.set("fullinertia"," ".join(str(float(v)*scale) for v in inert.get("fullinertia").split()))
    if payload:
        pack=E.SubElement(palm,"body",name="assumed_payload",pos="0 .025 .045")
        E.SubElement(pack,"geom",type="box",size=".025 .009 .022",mass=str(payload),contype="0",conaffinity="0",rgba=".2 .4 .6 1")
    mesh_names=set()
    for body in palm.iter("body"):
        is_palm=body is palm
        for g in body.findall("geom"):
            switch = friction_geometry == "mesh" or (is_palm and friction_geometry == "mesh_palm") or (not is_palm and friction_geometry == "mesh_fingers")
            if g.get("mesh"):
                mesh_names.add(g.get("mesh"))
                if switch:
                    g.set("contype","2");g.set("conaffinity","3");g.set("group","3")
            if g.get("type")=="capsule" and switch: 
                g.set("contype","0");g.set("conaffinity","0")
                continue
            if g.get("contype") not in ("1","2"): continue
            g.set("contype","2");g.set("conaffinity","3");g.set("condim","4")
            g.set("friction",f"{palm_mu if is_palm else finger_mu} .002 .0001")
            g.set("priority","1")
    assets=E.Element("asset")
    model.insert(3,assets)
    for m in src.findall("./asset/mesh"):
        if m.get("name") in mesh_names:
            m=copy.deepcopy(m);m.set("file",str((repo/m.get("file")).resolve())); assets.append(m)
    eq=E.SubElement(model,"equality")
    joints={j.get("name"):j for j in palm.iter("joint")}
    for j in src.findall("./equality/joint"):
        if j.get("joint1").startswith(PREFIX):
            eq.append(copy.deepcopy(j))
    motors=E.SubElement(model,"actuator")
    for i in AXES:
        name=f"{PREFIX}finger{i}"
        lo,hi=map(float,joints[name].get("range").split())
        dependent=next((j for j in eq if j.get("joint2")==name),None)
        if dependent is not None:
            a,b=map(float,joints[dependent.get("joint1")].get("range").split())
            x=np.linspace(lo,hi,20001)
            y=np.polynomial.polynomial.polyval(x,list(map(float,dependent.get("polycoef").split())))
            valid=x[(y>=a)&(y<=b)]
            lo,hi=float(valid[0]),float(valid[-1])
        E.SubElement(motors,"position",name=f"drive_{i}",joint=name,kp="3",kv=".08",ctrlrange=f"{lo} {hi}",forcerange=f"{-cap} {cap}")
    xml=E.tostring(model,encoding="unicode")
    return mj.MjModel.from_xml_string(xml), total, xml

def run(m, strategy, amp, duty, grouping, *, period=DUR, yaw=0., rot_x=0., rot_y=0., cycles=CYCLES, trace=False):
    d=mj.MjData(m)
    palm_id=m.body("rh_base_link").id
    ground=m.geom("floor").id
    aids=np.array([m.actuator(f"drive_{i}").id for i in AXES])
    jam0=np.array([m.joint(f"rh_finger{i}").qposadr[0] for i in AXES])
    base=np.array([.15,.10,OPEN,OPEN,OPEN,OPEN])
    q=np.array([np.clip(v,*m.actuator_ctrlrange[a]) for a,v in zip(aids,base)])
    d.qpos[jam0]=q
    for i in range(m.neq):
        j1,j2=m.eq_obj1id[i],m.eq_obj2id[i]
        d.qpos[m.jnt_qposadr[j1]]=np.polynomial.polynomial.polyval(d.qpos[m.jnt_qposadr[j2]],m.eq_data[i,:5])
    if rot_x or rot_y:
        drift=np.zeros(4); quat=np.zeros(4)
        mj.mju_euler2Quat(drift,np.deg2rad([rot_x,rot_y,0.]),"XYZ")
        mj.mju_mulQuat(quat,drift,d.qpos[3:7].copy())
        d.qpos[3:7]=quat
    if yaw:
        quat=np.zeros(4)
        mj.mju_mulQuat(quat,np.array([math.cos(yaw/2),0.,0.,math.sin(yaw/2)]),d.qpos[3:7].copy())
        d.qpos[3:7]=quat
    d.ctrl[:]=q
    for _ in range(round(1.5/DT)): mj.mj_step(m,d)
    start=d.qpos[:3].copy()
    try:
        fwd=d.xmat[palm_id].reshape(3,3)[:2,2].copy()
        fwd/=np.linalg.norm(fwd)
    except FloatingPointError:
        fwd=FORWARD.copy()
    side=np.array([-fwd[1],fwd[0]])
    pc=m.geom_bodyid==palm_id
    steps=round(period/DT)
    cnt=np.zeros(4)
    disp=[]; rows=[]; force_peak=0.; tiltmax=0.
    f=np.zeros(6)
    gmask=np.array(grouping)
    for i in range(steps*cycles):
        phase=(i%steps)/steps
        if strategy!="hold":
            phases=(phase+(gmask if strategy=="alternate" else 0))%1
            curl=np.where(phases<duty,phases/duty,(1-phases)/(1-duty))
            curl=.5-.5*np.cos(np.pi*curl)
            d.ctrl[2:]=np.minimum(q[2:]+amp*curl,m.actuator_ctrlrange[2:,1])
        mj.mj_step(m,d)
        zm=d.xmat[palm_id].reshape(3,3)[2,1]
        tiltmax=max(tiltmax,float(np.rad2deg(np.arccos(np.clip(zm,-1,1)))))
        force_peak=max(force_peak,float(np.max(np.abs(d.actuator_force))))
        if i % 5 == 0:
            pn=fn=0.
            for k,co in enumerate(d.contact):
                if ground not in (co.geom1,co.geom2): continue
                other=co.geom2 if co.geom1==ground else co.geom1
                mj.mj_contactForce(m,d,k,f)
                if pc[other]: pn+=f[0]
                else: fn+=f[0]
            cnt+=np.array([pn>.05,fn>.05,pn,fn])
            if trace:
                delta=d.qpos[:2]-start[:2]
                rows.append(dict(t=round((i+1)*DT,4),x_m=float(delta@fwd),y_m=float(delta@side),palm_normal_n=pn,finger_normal_n=fn,palm_z_m=float(d.qpos[2]),finger_21_rad=float(d.qpos[jam0[2]]),finger_31_rad=float(d.qpos[jam0[3]]),cmd_21_rad=float(d.ctrl[2]),cmd_31_rad=float(d.ctrl[3])))
        if (i+1)%steps==0: disp.append(float((d.qpos[:2]-start[:2])@fwd))
    delta=d.qpos[:2]-start[:2]; cs=cnt/(steps*cycles/5)
    f1=d.xmat[palm_id].reshape(3,3)[:2,2]
    yaw_change_deg=float(np.rad2deg(np.arctan2(f1@side,f1@fwd)))
    if not np.isfinite(d.qpos).all(): raise RuntimeError("nonfinite")
    return dict(strategy=strategy,yaw_change_deg=yaw_change_deg,forward_cm=float(delta@fwd*100),side_cm=float(delta@side*100),cycle_cm=np.round(np.asarray(disp)*100,5).tolist(),palm_contact_fraction=float(cs[0]),finger_contact_fraction=float(cs[1]),palm_mean_normal_n=float(cs[2]),finger_mean_normal_n=float(cs[3]),peak_actuator_effort_nm=force_peak,max_tilt_deg=tiltmax,warnings=int(sum(w.number for w in d.warning))), rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repo",type=Path,default=HERE/"upstream")
    p.add_argument("--out",type=Path,default=HERE/"results")
    p.add_argument("--quick",action="store_true")
    args=p.parse_args()
    rev=subprocess.check_output(["git","-C",str(args.repo),"rev-parse","HEAD"],text=True).strip()
    if rev!=PIN: raise ValueError(f"expected {PIN}; got {rev}")
    source=args.repo/"mjcf/robot_hand.xml"
    sets=[(p,f) for p in (.15,.35,.60) for f in (.35,.65,1.0)]
    if args.quick: sets=[(.35,.65)]
    groupings={"cross":[0.,.5,0.,.5],"inner_outer":[.5,0.,0.,.5]}
    allrows=[]; traces={}
    for palm, finger in sets:
        m,sm,xml=make_model(args.repo,palm,finger,.30,.05,"capsule")
        assert (m.nq,m.nv,m.nu,m.neq)==(18,17,6,5)
        for label, group in groupings.items():
            for strat,amp,duty in [("alternate",.32,.55),("alternate",.53,.62),("alternate",.53,.38)]+([("hold",0.,.55),("in_phase",.53,.62),("in_phase",.53,.38)] if label=="cross" else []):
                meta=dict(palm_mu=palm,finger_mu=finger,effort_cap_nm=.30,payload_kg=.05,geometry="capsule",group=label,amp_rad=amp,duty=duty,period_s=DUR,start_yaw_deg=0.)
                rec,tr=run(m,strat,amp,duty,group,trace=(palm,finger)==(.35,.65))
                allrows.append(meta|rec)
                if tr: traces[f"{label}_{strat}_{amp}_{duty}"]=tr
        if args.quick:
            for row in allrows: print(row)
    nominal=[r for r in allrows if r["palm_mu"]==.35 and r["finger_mu"]==.65 and r["strategy"]=="alternate"]
    best=max(nominal,key=lambda r: r["forward_cm"] if r["max_tilt_deg"]<60 and not r["warnings"] else -10000)
    checks=[]
    if not args.quick:
        for geo,cap,load,pf,ff in [("capsule",.15,.05,.35,.65),("capsule",.50,.05,.35,.65),("capsule",.30,0.,.35,.65),("capsule",.30,.10,.35,.65),("mesh",.30,.05,.35,.65),("mesh",.30,.05,.15,1.)]:
            m,_,_=make_model(args.repo,pf,ff,cap,load,geo)
            for strat in ("hold","alternate","in_phase"):
                rec,_=run(m,strat,best["amp_rad"],best["duty"],groupings[best["group"]])
                checks.append(dict(geometry=geo,effort_cap_nm=cap,payload_kg=load,palm_mu=pf,finger_mu=ff)|rec)
        m,_,_=make_model(args.repo,.35,.65,.30,.05,"capsule")
        for yaw in (-15,15,90):
            for strat in ("hold","alternate"):
                rec,_=run(m,strat,best["amp_rad"],best["duty"],groupings[best["group"]],yaw=np.deg2rad(yaw))
                checks.append(dict(geometry="capsule",effort_cap_nm=.30,payload_kg=.05,palm_mu=.35,finger_mu=.65,start_yaw_deg=yaw)|rec)
    args.out.mkdir(parents=True,exist_ok=True)
    for name, rows in traces.items():
        with (args.out/f"trace_{name}.csv").open("w") as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    report=dict(pin=PIN,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),mujoco=mj.__version__,source_hand_mass_kg=sm,normalized_hand_mass_kg=.379,nominal_payload_kg=.05,settle_s=1.5,cycle_s=DUR,cycles=CYCLES,best_nominal=best,screen=allrows,sensitivity=checks)
    (args.out/"report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(best=best,source_mass_kg=sm,screen=len(allrows),sensitivity=len(checks)),indent=2))

if __name__=="__main__": main()
