"""Loader untuk benchmark evaluasi: OptiBench, NL4OPT, MAMO."""
import json
import re
from dataclasses import dataclass
from typing import Optional, List

# Penanda kuat untuk mengenali entri "nilai objektif" di dalam dict `results`.
_OBJ_MARKER = re.compile(r"maximiz|minimiz|optimal", re.I)


def _extract_ground_truth(item: dict) -> float:
    """Ambil nilai objektif optimal dari satu item benchmark.

    Skema nyata OptiBench/NL4OPT: jawaban ada di `results` = {label: "value-as-string"},
    berisi variabel keputusan + nilai objektif. Objektif hampir selalu entri TERAKHIR
    (variabel didaftarkan lebih dulu); pengecualian langka di mana objektif diberi label
    "optimal/maximized/minimized" ditangkap lebih dulu. Fallback ke `answer`/`optimal_value`
    untuk skema lain (mis. MAMO).
    """
    results = item.get("results")
    if isinstance(results, dict) and results:
        keys = list(results.keys())
        if len(keys) == 1:
            key = keys[0]
        else:
            strong = [k for k in keys if _OBJ_MARKER.search(k)]
            key = strong[0] if len(strong) == 1 else keys[-1]
        return float(results[key])

    gt = item.get("answer")
    if gt is None:
        gt = item.get("optimal_value")
    return float(gt)


@dataclass
class BenchmarkSample:
    question: str
    ground_truth: float
    reference_formula: Optional[str] = None
    problem_type: Optional[str] = None   # "linear" | "nonlinear"
    has_table: Optional[bool] = None


def load_benchmark(name: str, path: str) -> List[BenchmarkSample]:
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data.get("data", list(data.values())[0])

    samples = []
    for item in data:
        question = item.get("question") or item.get("problem") or item.get("nl")
        samples.append(BenchmarkSample(
            question=question,
            ground_truth=_extract_ground_truth(item),
            reference_formula=item.get("solution") or item.get("formula"),
            problem_type=item.get("type"),
            has_table=item.get("has_table"),
        ))

    return samples
