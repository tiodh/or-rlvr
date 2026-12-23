import json, re, math, os, time
from collections import Counter, defaultdict

ROOT=os.path.expanduser("~/Projects/experiments/sirl-pgrpo")
t0=time.time()
def toks(s): return [w for w in re.split(r"[^a-z0-9]+", s.lower()) if len(w)>2]

train=json.load(open(f"{ROOT}/data/resocratic_29k_final.json"))
train_q=[t["question"] for t in train if t.get("question")]
N=len(train_q)
df=Counter(); train_sets=[]
for q in train_q:
    ts=set(toks(q)); train_sets.append(ts)
    df.update(ts)
# PRUNE: buang term ultra-umum (df>0.15N, stopword-like) & langka (df<3)
LO,HI=3,int(0.15*N)
keep={w for w,c in df.items() if LO<=c<=HI}
idf={w: math.log(N/(1+df[w])) for w in keep}
print(f"train n={N}  vocab_full={len(df)}  vocab_keep={len(keep)}  ({time.time()-t0:.0f}s)", flush=True)

def vec(q):
    tf=Counter(w for w in toks(q) if w in keep); v={}
    for w,c in tf.items(): v[w]=(1+math.log(c))*idf[w]
    n=math.sqrt(sum(x*x for x in v.values())) or 1.0
    return {w:x/n for w,x in v.items()}

train_vec=[vec(q) for q in train_q]
inv=defaultdict(list)
for i,v in enumerate(train_vec):
    for w,x in v.items(): inv[w].append((i,x))
print(f"index built ({time.time()-t0:.0f}s)", flush=True)

def max_sim(q):
    qv=vec(q); acc=defaultdict(float)
    for w,x in qv.items():
        for i,tx in inv[w]: acc[i]+=x*tx
    return max(acc.values()) if acc else 0.0

BEN=["nl4opt","mamo_easy","optibench","industryor","mamo_complex","optmath"]
print(f"\n{'benchmark':13} {'n':>4} {'NNsim_mean':>10} {'median':>7} {'%<0.15':>7} {'%<0.10':>7}", flush=True)
for b in BEN:
    d=json.load(open(f"{ROOT}/data/benchmarks/{b}.json"))
    qs=[x["question"] for x in d if x.get("question")]
    sims=sorted(max_sim(q) for q in qs)
    n=len(sims); mean=sum(sims)/n; med=sims[n//2]
    lo15=100*sum(1 for s in sims if s<0.15)/n; lo10=100*sum(1 for s in sims if s<0.10)/n
    print(f"{b:13} {n:>4} {mean:>10.3f} {med:>7.3f} {lo15:>6.1f}% {lo10:>6.1f}%  ({time.time()-t0:.0f}s)", flush=True)

print("\n=== train 'type' composition ===", flush=True)
for k,v in Counter(t.get("type","?") for t in train).most_common(12): print(f"  {v:5d}  {k}")
vn=sorted(t.get("var_num",0) for t in train if isinstance(t.get("var_num"),int))
print(f"\ntrain var_num: min={vn[0]} p25={vn[len(vn)//4]} med={vn[len(vn)//2]} p75={vn[3*len(vn)//4]} max={vn[-1]}")
print(f"\nDONE ({time.time()-t0:.0f}s)")
