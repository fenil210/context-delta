import json,collections,glob
for f in sorted(glob.glob('/workspace/research/diag/ruler_*.jsonl')):
    d=collections.defaultdict(list)
    for l in open(f):
        r=json.loads(l); d[(r['task'],r['len'])].append(r['score'])
    print(f.split('/')[-1])
    for k,v in sorted(d.items(), key=lambda x:(x[0][1],x[0][0])): print(f"  {k[1]:>5} {k[0]:<16} n={len(v):<3} acc={sum(v)/len(v):.3f}")
