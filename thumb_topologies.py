"""Select frozen exemplars for each four-finger topology using only first-stage data."""
import json,concurrent.futures as cf
import thumb_opt as g

def main():
    frozen=json.loads((g.O/'freeze.json').read_text())
    picks=[]
    for topology in ('wave','revwave','pairs','outer'):
        opts=[r for r in frozen['screen'] if r['family']=='four_finger_pattern' and r['params'][0]==topology]
        winner=max(opts,key=lambda row:g.rank(row['rows']))
        picks.append(tuple(winner['params']))
    (g.O/'topologies_freeze.json').write_text(json.dumps(dict(picks=picks,selection='three development conditions only',test=g.TEST),indent=2))
    with cf.ProcessPoolExecutor(max_workers=4) as ex: result=g.pack(g.run(ex,picks,g.TEST))
    (g.O/'topologies_report.json').write_text(json.dumps(result,indent=2))
    for r in result:print(r['params'],r['metrics'],flush=True)
if __name__=='__main__':main()
