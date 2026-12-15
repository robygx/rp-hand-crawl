"""Overlay the pinned bilateral URDF's right-hand collision geometry on baseline MJCF."""
import csv, hashlib, itertools, json, math, subprocess, time
import xml.etree.ElementTree as ET
import numpy as np
import crawl as c
PIN_FINE='3ba4e8264339a0ba1b86df8d5a14a51e6657238f'
root=c.HERE/'fine'
uf=root/'urdf/rp1_hand_bilateral_optimized.urdf'
u=ET.parse(uf)
src=c.HERE/'upstream'
assert subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()==PIN_FINE
assert subprocess.check_output(['git','-C',str(src),'rev-parse','HEAD'],text=True).strip()==c.PIN
links={l.get('name'):l for l in u.findall('link') if l.get('name').startswith('rh_')}
assert sum(len(l.findall('collision')) for l in links.values())==256
m0=ET.parse(src/'mjcf/robot_hand.xml')
for j in u.findall('joint'):
    n=j.find('child').get('link')
    if not n.startswith('rh_finger'): continue
    p=j.find('origin'); b=m0.find(f".//body[@name='{n}']")
    assert np.allclose(np.fromstring(p.get('xyz'),sep=' '),np.fromstring(b.get('pos'),sep=' '),atol=1e-7)
    q=np.zeros(4); c.mj.mju_euler2Quat(q,np.fromstring(p.get('rpy'),sep=' '),'XYZ')
    qb=np.fromstring(b.get('quat'),sep=' '); qb/=np.linalg.norm(qb)
    assert min(np.linalg.norm(q-qb),np.linalg.norm(q+qb))<1e-5,n

def model(mode, p, f, self_contact=True):
    baseline,_,xml=c.make_model(src,p,f,.3,.05,'capsule')
    if mode=='capsule' and self_contact: return baseline, [4,16]
    t=ET.fromstring(xml); assets=t.find('asset'); counts=[0,0]
    palm=t.find(".//body[@name='rh_base_link']")
    for b in palm.iter('body'):
        name=b.get('name'); is_palm=b is palm; idx=0 if is_palm else 1
        apply=name in links and (mode=='fine_all' or mode==('fine_palm' if is_palm else 'fine_fingers'))
        if not apply:
            for g in b.findall('geom'):
                if g.get('contype')=='2':
                    if not self_contact: g.set('conaffinity','1')
                    counts[idx]+=1
            continue
        for g in b.findall('geom'):
            if g.get('contype')=='2': b.remove(g)
        for co in links[name].findall('collision'):
            n=co.get('name'); o=co.find('origin'); me=co.find('geometry/mesh')
            v=np.fromstring(o.get('rpy'),sep=' '); quat=np.zeros(4); c.mj.mju_euler2Quat(quat,v,'XYZ')
            full=(uf.parent/me.get('filename')).resolve()
            assert full.is_relative_to(root/'meshes/collision/right_hand') and full.is_file()
            ET.SubElement(assets,'mesh',name=n,file=str(full),scale=me.get('scale','1 1 1'))
            ET.SubElement(b,'geom',name=n,mesh=n,type='mesh',pos=o.get('xyz'),quat=' '.join(map(str,quat)),contype='2',conaffinity='3' if self_contact else '1',group='3',condim='4',priority='1',friction=f'{p if is_palm else f} .002 .0001')
            counts[idx]+=1
    result=c.mj.MjModel.from_xml_string(ET.tostring(t,encoding='unicode'))
    for key in ('body_mass','body_inertia','body_ipos','qpos0','jnt_range','eq_data','actuator_ctrlrange','actuator_forcerange','actuator_gainprm','actuator_biasprm'):
        assert np.array_equal(getattr(result,key),getattr(baseline,key)),key
    assert (result.nq,result.nv,result.nu,result.neq)==(18,17,6,5)
    return result,counts

def main():
    out=c.HERE/'fine_results';out.mkdir(exist_ok=True)
    rows=[]
    nominal=(.35,.65)
    jobs=[(g,*nominal,True,ss,8) for g in ('capsule','fine_palm','fine_fingers','fine_all') for ss in ('hold','in_phase','alternate')]
    jobs += [('fine_all',p,f,True,ss,8) for p,f in itertools.product((.15,.35,.60),(.35,.65,1.0)) if (p,f)!=nominal for ss in ('hold','alternate')]
    jobs += [(g,*nominal,True,'alternate',24) for g in ('capsule','fine_all')]
    jobs += [(g,*nominal,False,ss,8) for g in ('capsule','fine_all') for ss in ('hold','alternate')]
    cache={}
    for g,p,f,selfc,ss,cy in jobs:
        key=(g,p,f,selfc)
        if key not in cache: cache[key]=model(*key)
        m,counts=cache[key]; t=time.monotonic()
        row,trace=c.run(m,ss,.53,.38,[0.,.5,0.,.5],cycles=cy,trace=(p,f)==nominal and cy==8 and selfc)
        rows.append(dict(geometry=g,palm_count=counts[0],finger_count=counts[1],palm_mu=p,finger_mu=f,self_contact=selfc,cycles=cy,wall_s=time.monotonic()-t)|row)
        print(g,p,f,selfc,ss,cy,counts,round(row['forward_cm'],3),row['warnings'],flush=True)
        if trace:
            with (out/f'{g}_{ss}.csv').open('w') as fp:
                w=csv.DictWriter(fp,fieldnames=trace[0]);w.writeheader();w.writerows(trace)
    assert all(r['warnings']==0 and math.isfinite(r['forward_cm']) for r in rows)
    (out/'report.json').write_text(json.dumps(dict(base_commit=c.PIN,fine_commit=PIN_FINE,fine_urdf_sha256=hashlib.sha256(uf.read_bytes()).hexdigest(),mujoco=c.mj.__version__,rows=rows),indent=2))
if __name__=='__main__': main()
