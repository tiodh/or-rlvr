"""
Detektor 'teknik lanjut' dari KODE via AST (untuk bonus Stage-2, run R3).

Kenapa AST, bukan .lp: model nonlinear TIDAK BISA ditulis ke format LP
(writeProblem gagal / segfault), jadi deteksi nonlinear lewat .lp mustahil.
Membaca struktur kode langsung robust dan tak bergantung eksekusi.

Deteksi:
  - nonlinear : perkalian antar-variabel keputusan (var*var), var/var, var**k,
                atau transenden(var)  -> kuadratik/bilinear/nonlinear
  - binary    : ada addVar(vtype="BINARY") / "B"
  - bigm      : pola Big-M linearisasi disjunctive: konstanta besar * (1 - y) atau
                * y di dalam addCons, dengan y variabel biner.

Dipakai TERPISAH dari reward L0-L6 lama; tidak menyentuh graded.py.
"""
import ast
import re

NONLIN_FUNCS = {"sqrt", "exp", "log", "log2", "log10", "sin", "cos", "tan",
                "sinh", "cosh", "tanh", "pow", "power"}


def _extract_code(text: str) -> str:
    for op, cl in [("```python", "```"), ("```", "```"), ("[CODE]", "[/CODE]")]:
        if op in text:
            seg = text.split(op, 1)[1]
            if cl in seg:
                seg = seg.split(cl, 1)[0]
            return seg.strip()
    return text


class _TechAnalyzer(ast.NodeVisitor):
    def __init__(self):
        self.vars = set()        # skalar var keputusan
        self.containers = set()  # x[i] = addVar(...) / x = {..addVar..}
        self.binary_names = set()

    def _is_addvar(self, node):
        return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "addVar")

    def _vtype_of(self, call):
        for kw in call.keywords:
            if kw.arg == "vtype" and isinstance(kw.value, ast.Constant):
                return str(kw.value.value).upper()
        # positional vtype jarang; abaikan
        return None

    def collect(self, tree):
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and self._is_addvar(node.value):
                vt = self._vtype_of(node.value)
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        self.vars.add(t.id)
                        if vt in ("BINARY", "B"):
                            self.binary_names.add(t.id)
                    elif isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name):
                        self.containers.add(t.value.id)
            elif isinstance(node, ast.Assign) and any(
                    self._is_addvar(n) for n in ast.walk(node.value)):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        self.containers.add(t.id)

    def _has_var(self, node):
        for n in ast.walk(node):
            if isinstance(n, ast.Name) and n.id in self.vars:
                return True
            if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) \
                    and n.value.id in self.containers:
                return True
        return False

    def is_nonlinear(self, tree):
        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp):
                if isinstance(node.op, ast.Mult) and self._has_var(node.left) and self._has_var(node.right):
                    return True
                if isinstance(node.op, ast.Div) and self._has_var(node.right):
                    return True
                if isinstance(node.op, ast.Pow) and self._has_var(node.left):
                    return True
            elif isinstance(node, ast.Call):
                fn = node.func
                name = fn.attr if isinstance(fn, ast.Attribute) else (
                    fn.id if isinstance(fn, ast.Name) else None)
                if name in NONLIN_FUNCS and any(self._has_var(a) for a in node.args):
                    return True
        return False


_BIGM = re.compile(r"\b(?:[1-9]\d{2,}|M|BIG_?M|bigM)\b\s*\*\s*\(?\s*1?\s*-?\s*\w")


def detect(text: str) -> dict:
    """Return {nonlinear, binary, bigm, any} dari kode di `text`."""
    code = _extract_code(text)
    out = {"nonlinear": False, "binary": False, "bigm": False}
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return {**out, "any": False}
    a = _TechAnalyzer()
    a.collect(tree)
    out["nonlinear"] = a.is_nonlinear(tree)
    out["binary"] = len(a.binary_names) > 0
    # Big-M: pola konstanta besar * (1 - y) DAN ada variabel biner
    out["bigm"] = bool(a.binary_names) and bool(_BIGM.search(code))
    out["any"] = out["nonlinear"] or out["binary"] or out["bigm"]
    return out
