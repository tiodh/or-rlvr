"""
Value-anchored rewards TANPA koefisien tuned. Ordering ditentukan EMPIRIS (ladder
eksekusi SCIP = taksonomi L0-L5), dan GRPO z-normalize reward per-grup -> skala
absolut tak relevan, hanya urutan + jarak relatif yang penting. Tak ada bobot
(β/γ) yang di-tune di data training (yang distribusinya beda dari benchmark).

TieredRewardFunction:  R = tier + shape
  tier dari SCIPSandbox.status:
    0 format_error/syntax_error/exec_error   (kode rusak)
    1 infeasible/unbounded                    (jalan, tak ada solusi valid)
    2 wrong_value                             (feasible, objektif keluar, value SALAH)
    3 correct/correct_formula                 (value BENAR)
  shape = (R_var+R_obj+R_con)/3  HANYA saat tier==2 (tempat wrong_value hidup),
  else 0. Correctness dominan by construction; struktur tak pernah menimpa tier,
  tak memberi hadiah pada kode rusak, dan tak bikin formulasi-benar-tapi-beda rugi.

GradedValueRewardFunction:  parameter-free value-proximity
  R = 0 kalau tak exec; else max(0, 1 - |obj - answer| / max(|answer|,1)).
  correct -> ~1.0 ; wrong_value -> partial (makin dekat makin tinggi). Tanpa struktur.
"""
from typing import List, Optional
from collections import Counter

from .solver import SCIPSandbox
from .structure import StructureRewardFunction, capture_structure


def _con_keys(struct, level):
    """Signature name-invariant per level (tangga monoton full ⊆ coef ⊆ topo)."""
    out = []
    for c in struct["cons"]:
        terms = c["terms"]
        if level == "topo":
            k = tuple(sorted(len(m) for m in terms))                       # arity/shape
        elif level == "coef":
            k = frozenset((len(m), round(float(v), 4)) for m, v in terms.items())
        else:  # full
            k = (frozenset((len(m), round(float(v), 4)) for m, v in terms.items()),
                 round(float(c["rhs"]), 4) if c.get("rhs") is not None else None)
        out.append(k)
    return Counter(out)


def _inter(a, b):
    return sum((a & b).values())

_STATUS_TIER = {
    "format_error": 0, "syntax_error": 0, "exec_error": 0,
    "infeasible": 1, "unbounded": 1,
    "wrong_value": 2,
    "correct": 3, "correct_formula": 3,
}
_EXECUTED = {"infeasible", "unbounded", "wrong_value", "correct", "correct_formula"}


class TieredRewardFunction:
    """Interface harness: __call__(completions, ground_truths, reference_codes) -> (rewards, comps)."""

    def __init__(self, timeout: int = 10):
        self.sandbox = SCIPSandbox(timeout=timeout)
        self.struct = StructureRewardFunction()  # normalize=True -> komponen [0,1]

    def score_one(self, completion, ground_truth, reference_code):
        res = self.sandbox.run(completion, ground_truth)
        st = (res.status or "").lower()
        tier = _STATUS_TIER.get(st, 0)
        shape = 0.0
        sc = {"R_var": 0.0, "R_obj": 0.0, "R_con": 0.0}
        if tier == 2 and reference_code is not None:
            _, sc = self.struct.score_one(completion, reference_code)
            shape = (sc["R_var"] + sc["R_obj"] + sc["R_con"]) / 3.0
        reward = tier + shape
        comp = {
            "tier": tier, "status": st,
            "R_value": 1.0 if tier == 3 else 0.0,
            "R_exec": 1.0 if st in _EXECUTED else 0.0,
            "R_struct": round(shape, 3),
            "R_var": sc["R_var"], "R_obj": sc["R_obj"], "R_con": sc["R_con"],
            "objval": res.objective_value,
        }
        return round(reward, 4), comp

    def __call__(self, completions, ground_truths, reference_codes=None):
        n = len(completions)
        if ground_truths is None:
            ground_truths = [None] * n
        if reference_codes is None:
            reference_codes = [None] * n
        rewards, comps = [], []
        for comp, gt, ref in zip(completions, ground_truths, reference_codes):
            r, c = self.score_one(comp, gt, ref)
            rewards.append(r)
            comps.append(c)
        return rewards, comps


class GatedRewardFunction:
    """R_gated = 1.0 kalau BENAR (eksekusi objval cocok), else eps * R_struct.
    Kebenaran-eksekusi jadi gerbang; struktur turun jadi tiebreak kecil di antara
    sesama-salah. GRPO scale-invariant -> eps hanya menggigit di grup MIXED
    (correct + wrong bersamaan): correct selalu dominan, confident-wrong-structure
    tak bisa dapat advantage positif (beda kunci vs tiered). eps=0 -> pure-binary.
    Interface: __call__(completions, ground_truths, reference_codes) -> (rewards, comps)."""

    def __init__(self, timeout: int = 10, epsilon: float = 0.15):
        self.sandbox = SCIPSandbox(timeout=timeout)
        self.struct = StructureRewardFunction()  # normalize=True -> komponen [0,1]
        self.epsilon = epsilon

    def score_one(self, completion, ground_truth, reference_code):
        res = self.sandbox.run(completion, ground_truth)
        st = (res.status or "").lower()
        tier = _STATUS_TIER.get(st, 0)
        correct = tier == 3
        sc = {"R_var": 0.0, "R_obj": 0.0, "R_con": 0.0}
        r_struct = 0.0
        if not correct and reference_code is not None:
            _, sc = self.struct.score_one(completion, reference_code)
            r_struct = (sc["R_var"] + sc["R_obj"] + sc["R_con"]) / 3.0
        reward = 1.0 if correct else self.epsilon * r_struct
        comp = {
            "tier": tier, "status": st,
            "R_value": 1.0 if correct else 0.0,
            "R_exec": 1.0 if st in _EXECUTED else 0.0,
            "R_struct": round(r_struct, 3),
            "R_var": sc["R_var"], "R_obj": sc["R_obj"], "R_con": sc["R_con"],
            "objval": res.objective_value,
        }
        return round(reward, 4), comp

    def __call__(self, completions, ground_truths, reference_codes=None):
        n = len(completions)
        if ground_truths is None:
            ground_truths = [None] * n
        if reference_codes is None:
            reference_codes = [None] * n
        rewards, comps = [], []
        for comp, gt, ref in zip(completions, ground_truths, reference_codes):
            r, c = self.score_one(comp, gt, ref)
            rewards.append(r)
            comps.append(c)
        return rewards, comps


class ComponentRewardFunction:
    """Reward correctness-gated + TELEMETRY per-komponen (var/obj/topology/coef/rhs).
    Tujuan (Metode 2.7): reward TAK menyembunyikan masalah — tiap komponen formulasi
    diverifikasi ke reference & di-log per step, sehingga KETAHUAN komponen mana yang
    gagal dan apakah RL memperbaikinya. Reward tetap gated (tak membiaskan), telemetri
    murni observasional (tak menyetir gradien struktur -> anti reward-hacking)."""

    def __init__(self, timeout: int = 10, epsilon: float = 0.15):
        self.sandbox = SCIPSandbox(timeout=timeout)
        self.struct = StructureRewardFunction()
        self.epsilon = epsilon

    def score_one(self, completion, ground_truth, reference_code):
        res = self.sandbox.run(completion, ground_truth)
        st = (res.status or "").lower()
        tier = _STATUS_TIER.get(st, 0)
        correct = tier == 3
        rel = None
        if res.objective_value is not None and ground_truth is not None:
            rel = abs(res.objective_value - ground_truth) / max(abs(ground_truth), 1.0)
        # reward: gated (L5=1, L4=eps*value-proximity, <=L3=0)
        if correct:
            reward = 1.0
        elif rel is not None:
            reward = self.epsilon * max(0.0, 1.0 - rel)
        else:
            reward = 0.0
        comp = {"tier": tier, "status": st, "objval": res.objective_value,
                "R_value": 1.0 if correct else 0.0,
                "rel_err": round(rel, 4) if rel is not None else None,
                "R_var": 0.0, "R_obj": 0.0, "R_con": 0.0,
                "R_topology": 0.0, "R_coef": 0.0, "R_rhs": 0.0}
        # telemetri per-komponen (vs reference)
        gs = capture_structure(self.sandbox.extract_code_block(completion) or "") if reference_code else None
        rs = capture_structure(reference_code) if reference_code else None
        if gs and rs and rs.get("cons"):
            _, sc = self.struct.score_one(completion, reference_code)
            comp["R_var"], comp["R_obj"], comp["R_con"] = sc["R_var"], sc["R_obj"], sc["R_con"]
            n_ref = len(rs["cons"])
            mt = min(_inter(_con_keys(gs, "topo"), _con_keys(rs, "topo")), n_ref)
            mc = min(_inter(_con_keys(gs, "coef"), _con_keys(rs, "coef")), mt)
            mf = min(_inter(_con_keys(gs, "full"), _con_keys(rs, "full")), mc)
            comp["R_topology"] = round(mt / n_ref, 3)
            comp["R_coef"] = round(mc / n_ref, 3)
            comp["R_rhs"] = round(mf / n_ref, 3)
        return round(reward, 4), comp

    def __call__(self, completions, ground_truths, reference_codes=None):
        n = len(completions)
        if ground_truths is None:
            ground_truths = [None] * n
        if reference_codes is None:
            reference_codes = [None] * n
        rewards, comps = [], []
        for c, gt, ref in zip(completions, ground_truths, reference_codes):
            r, cp = self.score_one(c, gt, ref)
            rewards.append(r)
            comps.append(cp)
        return rewards, comps


class GradedValueRewardFunction:
    """Interface harness: __call__(completions, ground_truths) -> (rewards, comps)."""

    def __init__(self, timeout: int = 10):
        self.sandbox = SCIPSandbox(timeout=timeout)

    def score_one(self, completion, ground_truth):
        res = self.sandbox.run(completion, ground_truth)
        st = (res.status or "").lower()
        if st not in _EXECUTED or res.objective_value is None or ground_truth is None:
            return 0.0, {"status": st, "R_value": 0.0, "rel_err": None,
                         "objval": res.objective_value}
        denom = max(abs(ground_truth), 1.0)
        rel = abs(res.objective_value - ground_truth) / denom
        reward = max(0.0, 1.0 - rel)
        return round(reward, 4), {"status": st, "R_value": round(reward, 3),
                                  "rel_err": round(rel, 4), "objval": res.objective_value}

    def __call__(self, completions, ground_truths, reference_codes=None):
        n = len(completions)
        if ground_truths is None:
            ground_truths = [None] * n
        rewards, comps = [], []
        for comp, gt in zip(completions, ground_truths):
            r, c = self.score_one(comp, gt)
            rewards.append(r)
            comps.append(c)
        return rewards, comps
