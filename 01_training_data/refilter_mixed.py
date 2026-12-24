"""(a) RE-FILTER prompt RLVR ke band MENENGAH (gradien GRPO). TANPA GPU — pakai
screening mentah data/rlvr_prompt_stats.jsonl (k=4/prompt) yang sudah ada.

Prompt lama (rlvr_prompts_filtered) = n_correct>=~4 (SFT sudah benar) -> saturasi.
Yang kita mau: n_correct < 4 (masih ada headroom correctness) -> reward punya gradien.
  - band binary-sweet {1,2,3}: variance dalam grup untuk R_value biner
  - n_correct=0: saturasi utk biner TAPI dense reward (tiered/graded) tetap bergradien
Output di-TAG n_correct + band, jadi bisa disubset saat training/analisis.
"""
import json, collections

STATS = "data/rlvr_prompt_stats.jsonl"
POOL = "data/resocratic_29k_final.json"
OUT = "data/rlvr_prompts_mixed.json"

stats = [json.loads(l) for l in open(STATS) if l.strip()]
pool = json.load(open(POOL))
# index by question (normalisasi whitespace)
def norm(s): return " ".join((s or "").split())
by_q = {norm(it["question"]): it for it in pool}

out = []; miss = 0; band = collections.Counter()
for s in stats:
    nc = s.get("n_correct")
    if nc is None or nc >= 4:      # buang saturasi-benar
        continue
    it = by_q.get(norm(s["q"]))
    if it is None:
        miss += 1; continue
    rec = dict(it)                  # nl_solution, question, code_solution, answer, type, var_num, length
    rec["n_correct"] = nc
    rec["n_executed"] = s.get("n_executed")
    rec["screen_band"] = "mixed" if 1 <= nc <= 3 else "hard0"
    out.append(rec)
    band[nc] += 1

json.dump(out, open(OUT, "w"))
print(f"screened(stats)={len(stats)}  ditulis={len(out)}  tak-ketemu-di-pool={miss}")
print(f"dist n_correct (ditulis): {dict(sorted(band.items()))}")
print(f"  band 'mixed' (nc 1-3, sweet-spot biner) = {sum(v for k,v in band.items() if 1<=k<=3)}")
print(f"  band 'hard0' (nc=0, hanya dense) = {band.get(0,0)}")
print(f"  type dist: {dict(collections.Counter(r['type'] for r in out))}")
print(f"-> {OUT}")
