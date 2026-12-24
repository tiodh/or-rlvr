"""Self-consistency value-voting: greedy@1 vs SC@8 (modal objval) pada subsample 60/bench, SFT."""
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
random.seed(0)
sub={}
for b in BEN:
    s=load_benchmark(b, next(x["path"] for x in cfg["evaluation"]["benchmarks"] if x["name"]==b))
    idx=sorted(random.sample(range(len(s)), min(60,len(s))))
    sub[b]=[(i,s[i]) for i in idx]
print(f"[SC] subset {sum(len(v) for v in sub.values())} soal, SFT",flush=True)
eng=VLLMEngine(cfg,"checkpoints/sft_instruct/final")
sb=SCIPSandbox(timeout=15); OK={"correct","correct_formula"}
def objval(text,gt):
    r=sb.run(text, ground_truth=gt); return r.objective_value if r.status not in ("format_error","syntax_error") else None
def mode1pct(vals):  # modal objval, cluster 1% relatif
    vals=[v for v in vals if v is not None]
    if not vals: return None
    best=None;bc=-1
    for v in vals:
        c=sum(1 for u in vals if abs(u-v)/max(abs(v),1)<0.01)
        if c>bc: bc=c;best=v
    return best
flat=[(b,i,s) for b in BEN for (i,s) in sub[b]]
gp_sp=SamplingParams(temperature=0.0,n=1,max_tokens=8192)
sc_sp=SamplingParams(temperature=0.8,n=8,max_tokens=8192,seed=0)
tp=[TokensPrompt(prompt_token_ids=eng.tokenizer(build_prompt(s.question))["input_ids"]) for (_,_,s) in flat]
print("[SC] generate greedy...",flush=True); g_out=eng.llm.generate(tp,gp_sp,lora_request=eng.lora_request)
print("[SC] generate SC@8...",flush=True); s_out=eng.llm.generate(tp,sc_sp,lora_request=eng.lora_request)
res=collections.defaultdict(lambda:[0,0,0])  # bench -> [n, greedy_correct, sc_correct]
for (b,i,s),go,so in zip(flat,g_out,s_out):
    gt=s.ground_truth
    gv=objval(go.outputs[0].text,gt)
    gcorr=gv is not None and abs(gv-gt)/max(abs(gt),1)<1e-6
    svs=[objval(c.text,gt) for c in so.outputs]
    m=mode1pct(svs)
    scorr=m is not None and abs(m-gt)/max(abs(gt),1)<1e-6
    r=res[b]; r[0]+=1; r[1]+=gcorr; r[2]+=scorr
print("\n=== GREEDY@1 vs SELF-CONSISTENCY@8 (value voting) ===",flush=True)
print(f"{'bench':13}{'n':>4}{'greedy%':>9}{'SC@8%':>8}{'Δpp':>7}")
tn=tg=ts=0
for b in BEN:
    n,g,s=res[b]; tn+=n;tg+=g;ts+=s
    print(f"{b:13}{n:>4}{100*g/n:>8.1f}{100*s/n:>7.1f}{100*(s-g)/n:>+6.1f}")
print(f"{'TOTAL':13}{tn:>4}{100*tg/tn:>8.1f}{100*ts/tn:>7.1f}{100*(ts-tg)/tn:>+6.1f}")
json.dump({b:res[b] for b in BEN}, open("results/self_consistency_sft.json","w"))
print("DONE",flush=True)
