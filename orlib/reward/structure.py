"""
Structure-aware reward (SIRL-style, SCIP+ReSocratic) via EXECUTION-BASED
monomial capture.

Kenapa execution-capture, bukan AST-regex atau .lp atau live-model introspection:
  - .lp                 : linear-only, segfault nonlinear.
  - live-model getConss : API pyscipopt lemah (getValsLinear warning, expr None).
  - AST-regex           : melewatkan 57% code yang pakai for/quicksum.
  - EXEC-CAPTURE (ini)  : subclass Model, intercept addCons saat construction ->
                          tangkap SEMUA constraint (loop included) sbg monomial
                          {(vars): coef} + rhs + sense. Menangani nonlinear
                          polinomial (x*y -> ('x','y'); x**2 -> ('x','x')).

Reward (vs reference code_solution):
  R_exec = 1 kalau code jalan tanpa error, else 0
  R_var  = proporsi (var-count & vtype-multiset) cocok referensi
  R_obj  = 1 kalau sense + objektif-monomial cocok, else 0
  R_con  = proporsi constraint-monomial referensi yang match generated

CATATAN name-alignment: perbandingan monomial memakai NAMA variabel. Untuk
self-match (ref vs ref) nama identik -> sahih. Untuk RL nyata (generated vs ref)
nama bisa beda -> butuh nama kanonik (dependency p1) ATAU pencocokan
coefficient-multiset invariant-nama. Default modul: coefficient-multiset (invariant
nama) supaya tak bergantung p1 dulu; mode 'named' tersedia utk perbandingan ketat.
"""
import contextlib
import io
import math
import re

import pyscipopt as scip


class _TracedModel(scip.Model):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        object.__setattr__(self, "_cap", [])

    def addCons(self, cons, *a, **k):
        self._cap.append(cons)
        return super().addCons(cons, *a, **k)

    # no-op: kita hanya butuh STRUKTUR, tak menyelesaikan
    def optimize(self, *a, **k):
        pass

    def getStatus(self, *a, **k):
        return "optimal"

    def getVal(self, *a, **k):
        return 0.0

    def getObjVal(self, *a, **k):
        return 0.0


# Worker dijalankan di SUBPROCESS: aman utk kode model bebas + fd-level stdout
# suppression + timeout. Membaca code dari stdin, cetak JSON struktur ke fd 3.
_WORKER = r'''
import sys, os, json, math
# --- redirect C-level stdout/stderr (fd 1,2) ke /dev/null: cegah SCIP log bocor ---
_devnull = os.open(os.devnull, os.O_WRONLY)
os.dup2(_devnull, 1); os.dup2(_devnull, 2)
import pyscipopt as scip

_CAP = []
class _TM(scip.Model):
    def addCons(self, cons, *a, **k):
        _CAP.append(cons)
        return super().addCons(cons, *a, **k)
    def optimize(self, *a, **k): pass
    def getStatus(self, *a, **k): return "optimal"
    def getVal(self, *a, **k): return 0.0
    def getObjVal(self, *a, **k): return 0.0

# GANTI kelas Model secara GLOBAL -> apa pun gaya penulisan (Model(), pyscipopt.Model(),
# alias.Model(), from pyscipopt import Model) semuanya jadi _TM.
scip.Model = _TM
try:
    scip.scip.Model = _TM
except Exception: pass

_OUT = os.environ.get("STRUCT_OUT", "/dev/null")
code = sys.stdin.read()
ns = {"pyscipopt": scip, "quicksum": scip.quicksum, "Model": _TM, "math": math}
try:
    exec(code, ns)
except Exception:
    pass  # error di optimize/print OK — addCons sudah tertangkap saat construction

mdl = next((v for v in list(ns.values()) if isinstance(v, _TM)), None)
out = {"ok": False}
if mdl is not None and _CAP:
    cons = []
    for c in _CAP:
        try:
            terms = {"*".join(sorted(str(v) for v in k)): round(float(val), 4)
                     for k, val in c.expr.terms.items()}
            rhs = c._rhs if c._rhs is not None else c._lhs
            rhs = round(float(rhs), 4) if rhs is not None else None
            cons.append({"terms": terms, "rhs": rhs})
        except Exception:
            continue
    vtypes = {}
    try:
        for v in mdl.getVars(): vtypes[v.name] = v.vtype()
    except Exception: pass
    sense = None
    try:
        sense = "minimize" if mdl.getObjectiveSense().startswith("min") else "maximize"
    except Exception: pass
    out = {"ok": True, "n_var": len(vtypes), "vtypes": vtypes,
           "sense": sense, "cons": cons}
with open(_OUT, "w") as _f:
    _f.write(json.dumps(out))
'''


def capture_structure(code: str, timeout: int = 10):
    """Baca struktur kode via subprocess aman (fd-suppress + timeout + global Model patch).
    Return dict atau None. cons.terms: {tuple(vars): coef}."""
    import subprocess
    import sys as _sys
    import tempfile
    import os as _os
    import json as _json
    fd, path = tempfile.mkstemp(suffix=".json")
    _os.close(fd)
    try:
        env = dict(_os.environ, STRUCT_OUT=path)
        p = subprocess.Popen([_sys.executable, "-c", _WORKER],
                             stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, env=env)
        try:
            p.communicate(input=code.encode(), timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill(); p.communicate()
            return None
        with open(path) as f:
            data = f.read()
    except Exception:
        return None
    finally:
        try:
            _os.unlink(path)
        except Exception:
            pass
    if not data:
        return None
    try:
        out = _json.loads(data)
    except Exception:
        return None
    if not out.get("ok"):
        return None
    # ubah terms key "a*b" -> tuple utk perbandingan internal
    cons = [{"terms": {tuple(k.split("*")) if k else (): v
                       for k, v in ct["terms"].items()},
             "rhs": ct["rhs"]} for ct in out["cons"]]
    return {"n_var": out["n_var"], "vtypes": out["vtypes"],
            "sense": out["sense"], "cons": cons}


def _coef_multiset(struct, named=False):
    """Ubah constraint jadi multiset invariant-nama (default) / named."""
    out = []
    for c in struct["cons"]:
        if named:
            key = frozenset(c["terms"].items())
        else:
            # invariant nama: (arity-tuple-degree, coef) — buang nama, jaga bentuk+koef
            key = frozenset(((len(m), v) for m, v in c["terms"].items()))
        out.append((key, c["rhs"]))
    return out


def structure_reward(gen_code: str, ref_code: str, named: bool = False) -> dict:
    """Reward komponen [0,1] generated vs reference. R_exec dari gen; sisanya vs ref."""
    g = capture_structure(gen_code)
    R_exec = 1.0 if g is not None else 0.0
    r = capture_structure(ref_code)
    if g is None or r is None:
        return {"R_exec": R_exec, "R_var": 0.0, "R_obj": 0.0, "R_con": 0.0,
                "total": R_exec}

    # R_var: cocokkan multiset vtype + jumlah
    from collections import Counter
    gv, rv = Counter(g["vtypes"].values()), Counter(r["vtypes"].values())
    inter = sum((gv & rv).values())
    R_var = inter / max(sum(rv.values()), 1)

    # R_obj: sense cocok (objektif-monomial: pendekatan pertama = sense saja +
    # kehadiran constraint objektif; komparasi penuh butuh identifikasi obj-var)
    R_obj = 1.0 if (g["sense"] == r["sense"] and g["sense"] is not None) else 0.0

    # R_con: proporsi constraint-multiset referensi yang match generated
    gc = _coef_multiset(g, named)
    rc = _coef_multiset(r, named)
    from collections import Counter as C2
    gcount = C2(gc)
    matched = 0
    for key in rc:
        if gcount.get(key, 0) > 0:
            gcount[key] -= 1
            matched += 1
    R_con = matched / max(len(rc), 1)

    total = R_exec + R_var + R_obj + R_con
    return {"R_exec": round(R_exec, 3), "R_var": round(R_var, 3),
            "R_obj": round(R_obj, 3), "R_con": round(R_con, 3),
            "total": round(total, 3), "n_ref_cons": len(rc), "n_gen_cons": len(gc)}


def _extract_code(text: str) -> str:
    """Ambil blok ```python ...``` dari completion model."""
    m = re.search(r"```(?:python)?\s*(.+?)```", text, re.S)
    if m:
        return m.group(1).strip()
    return text


class StructureRewardFunction:
    """
    Reward sadar-struktur untuk TRL GRPOTrainer (SIRL-style, SCIP+ReSocratic).

    Interface harness: __call__(completions, reference_codes) -> (rewards, comps).
    Skala reward: (R_exec + R_var + R_obj + R_con) / 4  -> [0,1], atau bobot custom.
    named=False (default): coefficient-multiset invariant-nama (tak butuh p1).
    """

    def __init__(self, w_exec=1.0, w_var=1.0, w_obj=1.0, w_con=1.0,
                 named=False, normalize=True, timeout=None):
        self.w = (w_exec, w_var, w_obj, w_con)
        self.named = named
        self.normalize = normalize

    def score_one(self, completion, ref_code):
        code = _extract_code(completion)
        if ref_code is None:
            return 0.0, {"R_exec": 0, "R_var": 0, "R_obj": 0, "R_con": 0}
        c = structure_reward(code, ref_code, named=self.named)
        we, wv, wo, wc = self.w
        raw = (we * c["R_exec"] + wv * c["R_var"] + wo * c["R_obj"] + wc * c["R_con"])
        if self.normalize:
            raw = raw / max(sum(self.w), 1e-8)
        return round(raw, 4), c

    def __call__(self, completions, reference_codes):
        rewards, comps = [], []
        for comp, ref in zip(completions, reference_codes):
            r, c = self.score_one(comp, ref)
            rewards.append(r); comps.append(c)
        return rewards, comps
