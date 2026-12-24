"""
Reward ADITIF untuk ablation (run R1/R2/R3). TERPISAH dari graded.py (L0-L6 lama).

Skalar per-trajectory, dijumlahkan:
    R_format = w_format (0.5) jika ada blok kode yang valid, else 0
    R_exec   = w_exec   (1.0) jika kode benar-benar dieksekusi (sampai solver), else 0
    R_accur  = w_accur  (2.0) jika |y - y*| memenuhi toleransi eval, else 0
    reward   = R_format + R_exec + R_accur  (+ R_bonus utk R3)

Semua diturunkan dari SATU eksekusi SCIP per rollout (SCIPSandbox.run), lewat status:
    format_error                      -> format 0
    syntax_error / exec_error         -> format 1, exec 0
    infeasible / unbounded / wrong    -> format 1, exec 1, accur 0
    correct / correct_formula         -> format 1, exec 1, accur 1

Bonus Stage-2 (R3, opsional): +w_bonus jika BENAR dan kode memakai teknik lanjut
(nonlinear / binary / Big-M), dideteksi via AST (techniques.detect) -- BUKAN .lp.

Scoring DIPARALELKAN (ThreadPoolExecutor): SCIPSandbox.run jalan di subprocess,
jadi I/O-bound -> thread efektif. Tidak mengubah hasil, hanya lebih cepat.

Toleransi eval TETAP rel-err < 1e-6 (SCIPSandbox mengurusnya via ground_truth).
"""
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Tuple

from .solver import SCIPSandbox
from . import techniques

# status yang berarti kode benar-benar dieksekusi sampai solver
_EXECUTED = {"infeasible", "unbounded", "wrong_value", "correct", "correct_formula"}
_CORRECT = {"correct", "correct_formula"}


@dataclass
class AdditiveRewardConfig:
    w_format: float = 0.5
    w_exec: float = 1.0
    w_accur: float = 2.0
    w_bonus: float = 1.0
    use_bonus: bool = False      # True hanya untuk R3


class AdditiveRewardFunction:
    def __init__(self, config: AdditiveRewardConfig, timeout: int = 30, workers: int = 8):
        self.config = config
        self.sandbox = SCIPSandbox(timeout=timeout)
        self.workers = workers

    def _score_one(self, args) -> Tuple[float, str, dict]:
        text, gt, ref = args
        res = self.sandbox.run(text, gt, ref)
        st = res.status
        c = self.config
        r = 0.0
        comp = {"format": 0.0, "exec": 0.0, "accur": 0.0, "bonus": 0.0, "status": st}
        if st != "format_error":
            r += c.w_format; comp["format"] = c.w_format
        if st in _EXECUTED:
            r += c.w_exec; comp["exec"] = c.w_exec
        correct = st in _CORRECT
        if correct:
            r += c.w_accur; comp["accur"] = c.w_accur
        # bonus hanya jika BENAR dan pakai teknik lanjut (R3)
        if c.use_bonus and correct:
            tech = techniques.detect(text)
            if tech["any"]:
                r += c.w_bonus; comp["bonus"] = c.w_bonus
                comp["tech"] = {k: tech[k] for k in ("nonlinear", "binary", "bigm")}
        return r, st, comp

    def __call__(self, generated_texts: List[str],
                 ground_truths: List[Optional[float]],
                 reference_formulas: Optional[List[Optional[str]]] = None
                 ) -> Tuple[List[float], List[str], List[dict]]:
        n = len(generated_texts)
        if reference_formulas is None:
            reference_formulas = [None] * n
        args = list(zip(generated_texts, ground_truths, reference_formulas))
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            results = list(ex.map(self._score_one, args))
        rewards = [r for r, _, _ in results]
        statuses = [s for _, s, _ in results]
        comps = [c for _, _, c in results]
        return rewards, statuses, comps
