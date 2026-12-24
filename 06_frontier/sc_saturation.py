"""SC@k & pass@k saturation: generate N=16, hitung kurva k=1..16 (cari titik jenuh)."""
import os, sys, json, random, collections
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vllm
_o=vllm.LLM.__init__
vllm.LLM.__init__=lambda self,*a,**k:_o(self,*a,**{**k,"enforce_eager":True})
import yaml
from vllm import SamplingParams, TokensPrompt
from orlib.inference.vllm_engine import VLLMEngine
from orlib.reward.solver import SCIPSandbox
from orlib.evaluation.benchmarks import load_benchmark
from orlib.data.dataset import build_prompt
cfg=yaml.safe_load(open("config_eval_graded.yaml"))
BEN=["nl4opt","mamo_easy","optibench","industryor","mamo_complex","optmath"]
random.seed(0); flat=[]
for b in BEN:
    s=load_benchmark(b, next(x["path"] for x in cfg["evaluation"]["benchmarks"] if x["name"]==b))
    for i in sorted(random.sample(range(len(s)), min(60,len(s)))): flat.append((b,s[i]))
N=16
print(f"[sat] {len(flat)} soal × N={N}",flush=True)
eng=VLLMEngine(cfg,"checkpoints/sft_instruct/final")
sp=SamplingParams(temperature=0.8,n=N,max_tokens=8192,seed=0)
tp=[TokensPrompt(prompt_token_ids=eng.tokenizer(build_prompt(s.question))["input_ids"]) for (_,s) in flat]
outs=eng.llm.generate(tp,sp,lora_request=eng.lora_request)
sb=SCIPSandbox(timeout=15)
def ov(t,gt):
    r=sb.run(t,ground_truth=gt); return r.objective_value if r.status not in ("format_error","syntax_error") else None
data=[]
for (b,s),o in zip(flat,outs):
    gt=s.ground_truth
    vs=[ov(c.text,gt) for c in o.outputs]
    data.append({"gt":gt,"objvals":vs})
json.dump(data, open("results/sc_saturation.json","w"))
def correct(v,gt): return v is not None and abs(v-gt)/max(abs(gt),1)<1e-6
def mode(vs):
    vs=[v for v in vs if v is not None]
    if not vs: return None
    return max(vs, key=lambda v: sum(1 for u in vs if abs(u-v)/max(abs(v),1)<0.01))
print(f"\n{'k':>3}{'SC@k %':>9}{'pass@k %':>10}",flush=True)
n=len(data); curve=[]
for k in [1,2,3,4,6,8,12,16]:
    sc=sum(1 for d in data if correct(mode(d['objvals'][:k]), d['gt']))
    pk=sum(1 for d in data if any(correct(v,d['gt']) for v in d['objvals'][:k]))
    print(f"{k:>3}{100*sc/n:>8.1f}{100*pk/n:>9.1f}")
    curve.append({"k":k,"sc_at_k":round(100*sc/n,2),"pass_at_k":round(100*pk/n,2)})
json.dump({"n":n,"N":N,"curve":curve}, open("results/sc_saturation_curve.json","w"), indent=2)

# --- MLflow (decoupled-inline; .venv-rl punya mlflow) ---
try:
    import mlflow
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI","http://100.79.44.10:5500"))
    mlflow.set_experiment("sirl-p2-selfconsistency")
    with mlflow.start_run(run_name="sc-saturation"):
        mlflow.log_params({"method":"sc_saturation","N":N,"n_soal":n,"temp":0.8,
                           "checkpoint":"sft_instruct/final"})
        for row in curve:                       # metric per-k (step=k): kurva jenuh
            mlflow.log_metric("sc_at_k",   row["sc_at_k"],   step=row["k"])
            mlflow.log_metric("pass_at_k", row["pass_at_k"], step=row["k"])
            mlflow.log_metric("gap_sc_pass", round(row["pass_at_k"]-row["sc_at_k"],2), step=row["k"])
        mlflow.log_metric("sc_plateau",   curve[-1]["sc_at_k"])
        mlflow.log_metric("pass_ceiling", curve[-1]["pass_at_k"])
        mlflow.log_artifact("results/sc_saturation_curve.json")
    print("[mlflow] logged sc-saturation -> sirl-p2-selfconsistency",flush=True)
except Exception as e:
    print(f"[mlflow] skip: {e}",flush=True)
print("DONE",flush=True)
