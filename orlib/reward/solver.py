"""
SCIP solver sandbox.
Menjalankan kode Python dengan timeout, menangkap output solver.

CATATAN KEAMANAN: kode yang dieksekusi adalah output model (untrusted saat
RLVR rollout). Eksekusi dilakukan di subprocess terpisah dengan timeout, tetapi
TIDAK ada isolasi filesystem/network. Untuk produksi, jalankan di container /
firejail / seccomp. Lihat `_execute_with_timeout`.
"""
import ast
import subprocess
import sys
import tempfile
import os
import re
import json
import uuid
from dataclasses import dataclass
from typing import Optional


@dataclass
class SolverResult:
    status: str           # "format_error" | "syntax_error" | "exec_error"
                          # | "infeasible" | "unbounded" | "wrong_value"
                          # | "correct" | "correct_formula"
    objective_value: Optional[float] = None
    lp_content: Optional[str] = None
    error_message: Optional[str] = None


# {lp_path} di-inject oleh sandbox agar tiap rollout menulis ke file unik
# (menghindari race condition antar-proses paralel).
SCIP_TEMPLATE = """
import sys
import json
from pyscipopt import Model

{code}

# Capture results
#
# BUG YANG DIPERBAIKI (2026-07-12): dulu print(SCIP_RESULT) dan writeProblem()
# berada dalam SATU blok try, dengan writeProblem TEPAT SESUDAH print.
#   - print() ke pipe itu BLOCK-BUFFERED -> hasil nyangkut di buffer, belum keluar.
#   - writeProblem() menulis format LP, yang TIDAK mendukung model NONLINEAR
#     -> SIGSEGV (rc=-11) di dalam C SCIP. Segfault tak bisa ditangkap `except`.
#   - proses mati -> buffer tak pernah di-flush -> SCIP_RESULT HILANG
#     -> hasil yang sudah benar (status=optimal, objval valid) dinilai exec_error.
# Dampaknya: (a) 838 kunci jawaban ReSocratic hilang (94% soal nonlinear),
# (b) setiap kode NONLINEAR BENAR dari model dinilai L2 (0.2) alih-alih L5 (0.8)
#     -- reward menghukum jawaban yang benar, dan skor eval understated.
# Fix: FLUSH hasil sebelum apa pun yang bisa crash; writeProblem dipisah & dijaga.
try:
    result = {{
        "status": model.getStatus(),
        "objval": model.getObjVal() if model.getStatus() == "optimal" else None,
    }}
    print("SCIP_RESULT:" + json.dumps(result))
    sys.stdout.flush()          # <-- WAJIB: keluarkan hasil sebelum writeProblem
except Exception as e:
    print("SCIP_ERROR:" + str(e), file=sys.stderr)
    sys.exit(0)

# LP file hanya dipakai untuk pencocokan formula (L6). Kegagalannya TIDAK boleh
# menjatuhkan hasil yang sudah valid -- proses terpisah, di luar try di atas.
try:
    model.writeProblem("{lp_path}")
except Exception:
    pass
"""


class SCIPSandbox:
    def __init__(self, timeout: int = 30):
        self.timeout = timeout

    def extract_code_block(self, text: str) -> Optional[str]:
        """Ekstrak blok kode Python dari output model."""
        # cari ```python ... ``` atau ``` ... ``` atau <code>...</code>
        patterns = [
            r"```python\n(.*?)```",
            r"```\n(.*?)```",
            r"<code>(.*?)</code>",
        ]
        for pat in patterns:
            m = re.search(pat, text, re.DOTALL)
            if m:
                return m.group(1).strip()
        return None

    def check_format(self, text: str) -> bool:
        """L0: cek apakah output punya tiga segmen (reasoning/formula/code)."""
        has_reasoning = bool(re.search(r"(analysis|reasoning|think)", text, re.I))
        has_formula = bool(re.search(r"(minimize|maximize|subject to|s\.t\.|objective)", text, re.I))
        has_code = bool(re.search(r"```", text))
        return has_reasoning and has_formula and has_code

    def check_syntax(self, code: str) -> bool:
        """L1: cek syntax Python."""
        try:
            ast.parse(code)
            return True
        except SyntaxError:
            return False

    def run(self, generated_text: str, ground_truth: Optional[float] = None,
            reference_formula: Optional[str] = None) -> SolverResult:
        """
        Jalankan kode solver dan return SolverResult.
        Menentukan level L0-L6.
        """
        # L0: Format check
        if not self.check_format(generated_text):
            return SolverResult(
                status="format_error",
                error_message="Missing reasoning/formula/code segments"
            )

        # Ekstrak kode
        code = self.extract_code_block(generated_text)
        if code is None:
            return SolverResult(
                status="format_error",
                error_message="No code block found"
            )

        # L1: Syntax check
        if not self.check_syntax(code):
            return SolverResult(
                status="syntax_error",
                error_message="Python syntax error"
            )

        # L2: Execution check
        result = self._execute_with_timeout(code)
        if result is None:
            return SolverResult(
                status="exec_error",
                error_message="Execution timeout or runtime error"
            )

        status = (result.get("status") or "").lower()

        # L3: Infeasible / Unbounded
        if status in ("infeasible", "unbounded", "inforunbd"):
            return SolverResult(
                status="infeasible" if "infeasible" in status else "unbounded",
                error_message=f"Solver status: {status}"
            )

        obj_val = result.get("objval")
        if obj_val is None:
            return SolverResult(
                status="exec_error",
                error_message="No objective value returned"
            )

        # L4: Wrong value
        if ground_truth is not None:
            denom = max(abs(ground_truth), 1.0)
            rel_err = abs(obj_val - ground_truth) / denom
            if rel_err >= 1e-6:
                return SolverResult(
                    status="wrong_value",
                    objective_value=obj_val,
                    error_message=f"rel_err={rel_err:.6f}"
                )

        # L5: Correct value
        lp_content = result.get("lp_content")

        # L6: Correct + formula match
        if reference_formula is not None and lp_content is not None:
            if self._formula_match(lp_content, reference_formula):
                return SolverResult(
                    status="correct_formula",
                    objective_value=obj_val,
                    lp_content=lp_content
                )

        return SolverResult(
            status="correct",
            objective_value=obj_val,
            lp_content=lp_content
        )

    def _execute_with_timeout(self, code: str) -> Optional[dict]:
        """
        Jalankan kode dalam subprocess dengan timeout.
        Mengembalikan dict {status, objval, lp_content} atau None bila gagal.
        Tiap pemanggilan memakai file LP unik agar aman dipanggil paralel.
        """
        run_id = uuid.uuid4().hex
        lp_path = os.path.join(tempfile.gettempdir(), f"orlib_{run_id}.lp")
        script = SCIP_TEMPLATE.format(code=code, lp_path=lp_path)

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", suffix=".py",
                                             delete=False) as f:
                f.write(script)
                tmp_path = f.name

            proc = subprocess.run(
                # sys.executable = interpreter venv (punya pyscipopt); "python3"
                # sistem TIDAK punya pyscipopt -> ModuleNotFoundError -> exec_error.
                [sys.executable, tmp_path],
                capture_output=True, text=True,
                timeout=self.timeout,
            )
            parsed = None
            for line in proc.stdout.split("\n"):
                if line.startswith("SCIP_RESULT:"):
                    parsed = json.loads(line[len("SCIP_RESULT:"):])
                    break
            if parsed is None:
                return None
            parsed["lp_content"] = self._read_lp_file(lp_path)
            return parsed
        except subprocess.TimeoutExpired:
            return None
        except Exception:
            return None
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)
            if os.path.exists(lp_path):
                os.unlink(lp_path)

    def _read_lp_file(self, lp_path: str) -> Optional[str]:
        if os.path.exists(lp_path):
            with open(lp_path) as f:
                return f.read()
        return None

    def _formula_match(self, lp_content: str, reference: str) -> bool:
        """
        Pencocokan formula sederhana berdasarkan:
        - arah optimisasi (minimize/maximize)
        - jumlah variabel (approximate)
        Koefisien presisi dikalibrasi dari SFT error distribution.
        """
        lp_lower = lp_content.lower()
        ref_lower = reference.lower()

        # cek arah optimisasi
        lp_dir = "minimize" if "minimize" in lp_lower else "maximize"
        ref_dir = "minimize" if "minimize" in ref_lower else "maximize"
        if lp_dir != ref_dir:
            return False

        # hitung approximate jumlah variabel
        lp_vars = len(re.findall(r"\bx\d+\b|\b[a-z]_\d+\b", lp_lower))
        ref_vars = len(re.findall(r"\bx\d+\b|\b[a-z]_\d+\b", ref_lower))
        if abs(lp_vars - ref_vars) > max(2, 0.3 * max(lp_vars, ref_vars)):
            return False

        return True
