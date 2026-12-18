import json, os, sys, collections
C=sys.argv[1]; R=os.path.join(C,'runs')
rows=[json.loads(l) for l in open(os.path.join(R,'v7_rob1.jsonl'))]
CAND=json.load(open(os.path.join(C,'CAND.json')))
bad=collections.defaultdict(float)
for r in rows:
    if r['job']['cond']=='held-out base': bad[r['job']['name']]+=r['EENS']
keep=[n for n in CAND if bad[n]<=1e-9]
J=[dict(tag='v7_rob2',cond='held-out base',name=n,d=CAND[n],seed=s) for n in keep for s in range(15,40)]
J+=[dict(tag='v7_base',name=n,d=CAND[n],seed=s,save=True) for n in keep for s in range(10)]
json.dump(J,open(os.path.join(R,'v7_rob2.jobs.json'),'w')); print('stage 2 designs',keep,len(J),'runs')
