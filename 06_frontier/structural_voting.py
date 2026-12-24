"""Structural voting: generate N=8 (simpan teks), capture struktur, vote consensus.
Banding: greedy vs value-voting vs structural-voting (filter outlier)."""
import os, sys, json, random, collections
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vllm
_o=vllm.LLM.__init__
vllm.LLM.__init__=lambda self,*a,**k:_o(self,*a,**{**k,"enforce_eager":True})
import yaml
from vllm import SamplingParams, TokensPrompt
from orlib.inference.vllm_engine import VLLMEngine
from orlib.reward.solver import SCIPSandbox
from orlib.reward.structure import capture_structure
from orlib.evaluation.benchmarks import load_benchmark
from orlib.data.dataset import build_prompt
cfg=yaml.safe_load(open("config_eval_graded.yaml"))
BEN=["nl4opt","mamo_easy","optibench","industryor","mamo_complex","optmath"]
random.seed(0); flat=[]
for b in BEN:
    s=load_benchmark(b, next(x["path"] for x in cfg["evaluation"]["benchmarks"] if x["name"]==b))
    for i in sorted(random.sample(range(len(s)), min(60,len(s)))): flat.append((b,s[i]))
print(f"[struct-vote] {len(flat)} soal × N=8",flush=True)
eng=VLLMEngine(cfg,"checkpoints/sft_instruct/final")
sp=SamplingParams(temperature=0.8,n=8,max_tokens=8192,seed=0)
tp=[TokensPrompt(prompt_token_ids=eng.tokenizer(build_prompt(s.question))["input_ids"]) for (_,s) in flat]
outs=eng.llm.generate(tp,sp,lora_request=eng.lora_request)
sb=SCIPSandbox(timeout=15)
def feats(text):  # struktur: sense + hitung tipe var + nonlinear?
    st=capture_structure(sb.extract_code_block(text) or "")
    if not st: return None
    vt=collections.Counter(st["vtypes"].values())
    nonlin=any(len(k)>1 for c in st["cons"] for k in c.get("terms",{}))
    return (st["sense"], vt.get("BINARY",0)+vt.get("INTEGER",0), nonlin)  # (sense, n_int, nonlinear)
def ovs(text,gt):
    r=sb.run(text,ground_truth=gt); return r.objective_value if r.status not in ("format_error","syntax_error") else None
def correct(v,gt): return v is not None and abs(v-gt)/max(abs(gt),1)<1e-6
def mode_val(vs):
    vs=[v for v in vs if v is not None]
    return max(vs,key=lambda v:sum(1 for u in vs if abs(u-v)/max(abs(v),1)<0.01)) if vs else None
res=collections.defaultdict(lambda:[0,0,0,0])  # bench -> [n, greedy, value, struct]
for (b,s),o in zip(flat,outs):
    gt=s.ground_truth
    texts=[c.text for c in o.outputs]
    vals=[ovs(t,gt) for t in texts]
    fs=[feats(t) for t in texts]
    r=res[b]; r[0]+=1
    r[1]+= correct(vals[0],gt)           # greedy = sampel pertama (proxy)
    r[2]+= correct(mode_val(vals),gt)    # value voting
    # structural: consensus sense + nonlinear-flag, buang outlier, value-vote sisa
    valid=[(v,f) for v,f in zip(vals,fs) if f is not None]
    if valid:
        senses=collections.Counter(f[0] for _,f in valid); csense=senses.most_common(1)[0][0]
        nls=collections.Counter(f[2] for _,f in valid); cnl=nls.most_common(1)[0][0]
        keep=[v for v,f in valid if f[0]==csense and f[2]==cnl]
        r[3]+= correct(mode_val(keep) if keep else mode_val([v for v,_ in valid]), gt)
    else:
        r[3]+= correct(mode_val(vals),gt)
print(f"\n{'bench':13}{'greedy':>8}{'value':>8}{'struct':>8}",flush=True)
tn=tg=tv=ts=0; by_bench={}
for b in BEN:
    n,g,v,st=res[b]; tn+=n;tg+=g;tv+=v;ts+=st
    print(f"{b:13}{100*g/n:>7.1f}{100*v/n:>8.1f}{100*st/n:>8.1f}")
    by_bench[b]={"n":n,"greedy":round(100*g/n,2),"value":round(100*v/n,2),"struct":round(100*st/n,2)}
print(f"{'TOTAL':13}{100*tg/tn:>7.1f}{100*tv/tn:>8.1f}{100*ts/tn:>8.1f}")
print(f"\nvalue vs greedy: {100*(tv-tg)/tn:+.1f}pp | structural vs value: {100*(ts-tv)/tn:+.1f}pp",flush=True)

result={"n":tn,"greedy":round(100*tg/tn,2),"value":round(100*tv/tn,2),"struct":round(100*ts/tn,2),
        "struct_minus_value_pp":round(100*(ts-tv)/tn,2),"value_minus_greedy_pp":round(100*(tv-tg)/tn,2),
        "by_bench":by_bench}
json.dump(result, open("results/structural_voting.json","w"), indent=2)

# --- MLflow (decoupled-inline; .venv-rl punya mlflow) ---
try:
    import mlflow
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI","http://100.79.44.10:5500"))
    mlflow.set_experiment("sirl-p2-selfconsistency")
    with mlflow.start_run(run_name="structural-voting"):
        mlflow.log_params({"method":"structural_voting","N":8,"temp":0.8,"n_soal":tn,
                           "checkpoint":"sft_instruct/final"})
        mlflow.log_metrics({"greedy":result["greedy"],"value_voting":result["value"],
                            "structural_voting":result["struct"],
                            "struct_minus_value_pp":result["struct_minus_value_pp"],
                            "value_minus_greedy_pp":result["value_minus_greedy_pp"]})
        for b in BEN:
            mlflow.log_metric(f"{b}_struct", by_bench[b]["struct"])
            mlflow.log_metric(f"{b}_value",  by_bench[b]["value"])
        mlflow.log_artifact("results/structural_voting.json")
    print("[mlflow] logged structural-voting -> sirl-p2-selfconsistency",flush=True)
except Exception as e:
    print(f"[mlflow] skip: {e}",flush=True)
print("DONE",flush=True)
