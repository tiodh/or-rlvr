"""
Graded Reward Function L0-L6.
Taxonomy dari CodeRL (Le et al., NeurIPS 2022) + SIRL + ReSocratic.
"""
from dataclasses import dataclass
from typing import Optional, List, Tuple
from .solver import SCIPSandbox


@dataclass
class RewardConfig:
    L0_format: float = 0.0
    L1_syntax: float = 0.1
    L2_execution: float = 0.2
    L3_infeasible: float = 0.4
    L4_wrong_value: float = 0.6
    L5_correct: float = 0.8
    L6_formula_match: float = 1.0

    @classmethod
    def from_dict(cls, d: dict) -> "RewardConfig":
        return cls(**d)


class GradedRewardFunction:
    """
    Mengkonversi SolverResult menjadi scalar reward [0.0, 1.0].

    Taxonomy:
      L0 format_error    -> 0.0  (SIRL R_format, DeepSeek-R1)
      L1 syntax_error    -> 0.1  (CodeRL Le et al. 2022)
      L2 exec_error      -> 0.2  (CodeRL + SIRL R_exec)
      L3 infeasible      -> 0.4  (SIRL R_accur + SCIP status)
      L4 wrong_value     -> 0.6  (SIRL R_accur + CodeRL)
      L5 correct         -> 0.8  (SIRL R_accur=1)
      L6 correct+formula -> 1.0  (ReSocratic triple -- NOVEL)

    Koefisien dikalibrasi setelah SFT evaluation.

    Level -> nama atribut RewardConfig.
    """

    STATUS_TO_LEVEL = {
        "format_error":    "L0",
        "syntax_error":    "L1",
        "exec_error":      "L2",
        "infeasible":      "L3",
        "unbounded":       "L3",
        "wrong_value":     "L4",
        "correct":         "L5",
        "correct_formula": "L6",
    }

    LEVEL_TO_ATTR = {
        "L0": "L0_format",
        "L1": "L1_syntax",
        "L2": "L2_execution",
        "L3": "L3_infeasible",
        "L4": "L4_wrong_value",
        "L5": "L5_correct",
        "L6": "L6_formula_match",
    }

    def __init__(self, config: RewardConfig, timeout: int = 30):
        self.config = config
        self.sandbox = SCIPSandbox(timeout=timeout)

    def _reward_for_level(self, level: str) -> float:
        return getattr(self.config, self.LEVEL_TO_ATTR[level])

    def __call__(
        self,
        generated_texts: List[str],
        ground_truths: List[Optional[float]],
        reference_formulas: Optional[List[Optional[str]]] = None,
    ) -> Tuple[List[float], List[str]]:
        """
        Batch reward computation.
        Returns: (rewards, levels)
        """
        if reference_formulas is None:
            reference_formulas = [None] * len(generated_texts)

        rewards, levels = [], []
        for text, gt, ref in zip(generated_texts, ground_truths, reference_formulas):
            result = self.sandbox.run(text, gt, ref)
            level = self.STATUS_TO_LEVEL.get(result.status, "L0")
            rewards.append(self._reward_for_level(level))
            levels.append(level)

        return rewards, levels

    def calibrate_from_sft_errors(self, error_distribution: dict) -> dict:
        """
        Kalibrasi koefisien berdasarkan distribusi error dari SFT baseline.
        error_distribution: {"L0": 0.15, "L1": 0.20, ..., "L5": 0.10}

        Prinsip: level yang lebih sering muncul di early training
        mendapat gap reward lebih besar. Hasil dijamin monoton naik dan L6=1.0.
        """
        levels = ["L0", "L1", "L2", "L3", "L4", "L5", "L6"]
        total = sum(error_distribution.get(l, 0) for l in levels[:-1])

        values = {"L0": 0.0}
        running = 0.0
        for i, level in enumerate(levels[1:], 1):
            freq = error_distribution.get(levels[i - 1], 0)
            # gap proporsional dengan frekuensi error di level sebelumnya
            gap = (freq / max(total, 1e-8)) * 0.8 + 0.1 / len(levels)
            running += gap
            values[level] = min(round(running, 3), 1.0)

        # pastikan monoton (clamp tidak boleh menurunkan urutan) + target sempurna
        prev = 0.0
        for level in levels:
            values[level] = max(values[level], prev)
            prev = values[level]
        values["L6"] = 1.0

        for level, val in values.items():
            setattr(self.config, self.LEVEL_TO_ATTR[level], val)

        return values
