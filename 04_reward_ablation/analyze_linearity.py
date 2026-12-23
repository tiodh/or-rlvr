"""
BAGIAN 3 — Deteksi kesalahan model: merumuskan soal LINEAR menjadi NON-LINEAR.

Hipotesis (user): kegagalan di mamo_complex/optmath sebagian karena model salah
MEMAHAMI soal — merumuskan yang seharusnya LP/MILP menjadi non-linear — bukan
sekadar salah nilai. Akarnya misunderstanding, bukan aritmetika.

METODE (struktural, BUKAN keyword):
  1. Parse kode ter-generate jadi AST.
  2. Kumpulkan nama VARIABEL KEPUTUSAN: apa pun yang di-assign dari `.addVar(...)`,
     termasuk pola kontainer (x = {}; x[i] = m.addVar(...); x = [m.addVar()...]).
  3. Tandai NON-LINEAR bila ada, DI ANTARA variabel keputusan:
       - var * var        (Mult dgn variabel di KEDUA sisi)   -> kuadratik/bilinear
       - var / var        (var di penyebut)
       - var ** k         (basis mengandung var)
       - f(var) utk f in {sqrt,exp,log,sin,cos,tan,...}        -> transenden
     Koefisien*var (satu sisi saja) = LINEAR, tidak ditandai.

GROUND TRUTH linearity (untuk mengukur "linear -> dibuat non-linear"):
  - ReSocratic training : field `type` (linear-*/nonlinear-*)
  - optibench           : field `type` (idem)  <- UJI PALING BERSIH
  - nl4opt              : semua linear-notable
  - mamo/industryor/optmath : TIDAK ada label -> hanya prevalensi + korelasi status

Output: logs/linearity_<tag>.json + ringkasan.
Pakai: .venv/bin/python 04_reward_ablation/analyze_linearity.py --tag rlvr_graded_8k
"""
import argparse
import ast
import json
import os
from collections import Counter, defaultdict

BENCH = ["optibench", "nl4opt", "mamo_easy", "mamo_complex", "industryor", "optmath"]
BENCH_PATH = {b: f"./data/benchmarks/{b}.json" for b in BENCH}

NONLIN_FUNCS = {"sqrt", "exp", "log", "log2", "log10", "sin", "cos", "tan",
                "sinh", "cosh", "tanh", "pow", "power"}


def load_bench(b):
    d = json.load(open(BENCH_PATH[b]))
    d = d if isinstance(d, list) else d.get("data", list(d.values())[0])
    return d


def extract_code(text):
    """Ambil blok kode dari output model (```python ... ``` atau [CODE]...[/CODE])."""
    for op, cl in [("```python", "```"), ("```", "```"), ("[CODE]", "[/CODE]")]:
        if op in text:
            seg = text.split(op, 1)[1]
            if cl in seg:
                seg = seg.split(cl, 1)[0]
            return seg.strip()
    return text  # apa adanya (mungkin gagal parse -> ditangani pemanggil)


class LinAnalyzer(ast.NodeVisitor):
    def __init__(self):
        self.var_names = set()       # skalar: x = m.addVar()
        self.container_names = set() # x[i] = m.addVar()  atau  x = {...addVar...}

    def _is_addvar(self, node):
        return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "addVar")

    def collect_vars(self, tree):
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                rhs = node.value
                # x = m.addVar(...)
                if self._is_addvar(rhs):
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            self.var_names.add(t.id)
                        elif isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name):
                            self.container_names.add(t.value.id)
                # x[i] = m.addVar(...)
                # (target Subscript ditangani di atas)
                # x = {k: m.addVar() ...}  atau  [m.addVar() ...]  (comprehension/dict/list)
                if any(self._is_addvar(n) for n in ast.walk(rhs)):
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            self.container_names.add(t.id)
                        elif isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name):
                            self.container_names.add(t.value.id)

    def _has_var(self, node):
        """Apakah subekspresi mengandung variabel keputusan?"""
        for n in ast.walk(node):
            if isinstance(n, ast.Name) and n.id in self.var_names:
                return True
            if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) \
                    and n.value.id in self.container_names:
                return True
            # x.something (mis. akses atribut var) jarang, abaikan
        return False

    def find_nonlinear(self, tree):
        hits = Counter()
        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp):
                if isinstance(node.op, ast.Mult):
                    if self._has_var(node.left) and self._has_var(node.right):
                        hits["var*var"] += 1
                elif isinstance(node.op, ast.Div):
                    if self._has_var(node.right):
                        hits["var/var"] += 1
                elif isinstance(node.op, ast.Pow):
                    if self._has_var(node.left):
                        hits["var**k"] += 1
            elif isinstance(node, ast.Call):
                fn = node.func
                name = fn.attr if isinstance(fn, ast.Attribute) else (
                    fn.id if isinstance(fn, ast.Name) else None)
                if name in NONLIN_FUNCS and any(self._has_var(a) for a in node.args):
                    hits[f"{name}(var)"] += 1
        return hits


def analyze_code(text):
    """Return (parse_ok, is_nonlinear, hits, n_vars)."""
    code = extract_code(text)
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return False, None, Counter(), 0
    a = LinAnalyzer()
    a.collect_vars(tree)
    nvars = len(a.var_names) + len(a.container_names)
    if nvars == 0:
        return True, None, Counter(), 0  # tak ada var keputusan terdeteksi
    hits = a.find_nonlinear(tree)
    return True, (sum(hits.values()) > 0), hits, nvars


def gt_linearity(b, items):
    """True-linearity per item bila ada label; else None."""
    if b in ("optibench",):
        return [("nonlinear" not in str(it.get("type", ""))) for it in items]
    if b in ("nl4opt",):
        return [True] * len(items)   # semua linear-notable
    return [None] * len(items)       # tak ada label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="rlvr_graded_8k",
                    help="dir generasi di results/vllm/<tag>/")
    args = ap.parse_args()

    gen_dir = f"results/vllm/{args.tag}"
    cache_prefix = {
        "rlvr_graded_8k": "checkpoints__rlvr_instruct_graded__final__vllm",  # cache 4096 lama; status @8192 ada?
    }
    report = {}
    print(f"{'benchmark':<14}{'n':>5}{'parse_fail':>11}{'NONLIN%':>9}{'  (GT linear->NL)':>18}")
    print("-" * 72)
    grand = Counter()
    for b in BENCH:
        gpath = f"{gen_dir}/{b}.jsonl"
        if not os.path.exists(gpath):
            print(f"{b:<14} (generasi tak ada)"); continue
        raw = [json.loads(l) for l in open(gpath) if l.strip()]
        gens = raw[1:] if raw and "_meta" in raw[0] else raw
        items = load_bench(b)
        gt = gt_linearity(b, items)

        n = len(gens); pf = 0; nl = 0; novar = 0
        hitsum = Counter()
        # untuk uji linear->nonlinear: di antara yang GT-nya LINEAR, berapa dibuat NL
        gt_lin = 0; gt_lin_made_nl = 0
        per_item = []
        for i, g in enumerate(gens):
            ok, is_nl, hits, nvars = analyze_code(g.get("text", ""))
            if not ok:
                pf += 1; per_item.append({"i": i, "parse": False}); continue
            if is_nl is None:
                novar += 1
            elif is_nl:
                nl += 1; hitsum.update(hits)
            g_gt = gt[i] if i < len(gt) else None
            if g_gt is True:
                gt_lin += 1
                if is_nl:
                    gt_lin_made_nl += 1
            per_item.append({"i": i, "parse": True, "nonlinear": bool(is_nl),
                             "n_vars": nvars, "gt_linear": g_gt,
                             "hits": dict(hits)})
        grand.update(hitsum)
        nlpct = 100 * nl / max(n, 1)
        l2nl = f"{gt_lin_made_nl}/{gt_lin} ({100*gt_lin_made_nl/max(gt_lin,1):.1f}%)" if gt_lin else "—"
        print(f"{b:<14}{n:>5}{pf:>11}{nlpct:>8.1f}%{l2nl:>18}")
        report[b] = {"n": n, "parse_fail": pf, "no_var": novar,
                     "nonlinear": nl, "nonlinear_pct": round(nlpct, 1),
                     "gt_linear": gt_lin, "gt_linear_made_nonlinear": gt_lin_made_nl,
                     "hit_types": dict(hitsum), "per_item": per_item}
    print("-" * 72)
    print("konstruksi non-linear terbanyak:", dict(grand.most_common()))
    out = f"logs/linearity_{args.tag}.json"
    json.dump(report, open(out, "w"))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
