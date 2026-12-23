"""
Faktor kesalahan yang bisa DIUKUR dari pasangan (teks soal, kode yang dihasilkan).

Empat faktor:
  1. ARAH OBJEKTIF   — soal minta minimum atau maksimum? apakah model menuruti?
  2. UKURAN          — berapa entitas yang DISEBUT soal vs berapa variabel DIBUAT?
  3. CONSTRAINT      — berapa isyarat batasan di teks soal vs berapa addCons ditulis?
  4. RUMUSAN         — tipe variabel, pemakaian penampung `obj`, linearitas.

Semua dibandingkan dengan benar/salah, supaya terlihat faktor mana yang benar-benar
menentukan — bukan sekadar terlihat mencurigakan.

CATATAN KEJUJURAN: "entitas yang disebut soal" dan "isyarat batasan" diambil dengan
pola teks. Itu PERKIRAAN, bukan hitungan pasti — soal bisa menyebut entitas tanpa kata
bilangan, atau menyiratkan batasan tanpa frasa baku. Karena itu yang dilaporkan adalah
ARAH hubungan (kurang/pas/lebih), bukan angka mutlak.

Output: logs/factors.json
Pakai : .venv/bin/python 07_error_analysis/analyze_factors.py
"""
import json
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.classify_problems import classify, load_bench  # noqa: E402
from scripts.analyze_components import structure, extract_code  # noqa: E402

BENCH = ["optibench", "nl4opt", "mamo_easy", "mamo_complex", "industryor", "optmath"]
CACHE = "results/.cache__checkpoints__rlvr_instruct_graded__final__vllm__{}.jsonl"
GEN = "results/vllm/rlvr_graded_8k/{}.jsonl"

# --- 1) arah objektif dari teks soal ---
# KETAT: hanya KATA KERJA tujuan. Versi longgar sebelumnya ikut menangkap bahasa
# BATASAN ("a minimum of $10,000", "at least") lalu mengambil kemunculan TERAKHIR ->
# 115 soal salah divonis "arah salah", padahal model sudah benar. Diverifikasi manual
# 6/6 adalah kesalahan detektor. Tujuan dinyatakan di AWAL, batasan menyusul -> ambil
# kemunculan PERTAMA.
MIN_PAT = re.compile(r"\bminimi[sz]e\b|\bminimi[sz]ing\b|\bminimi[sz]ation\b", re.I)
MAX_PAT = re.compile(r"\bmaximi[sz]e\b|\bmaximi[sz]ing\b|\bmaximi[sz]ation\b", re.I)

# --- 2) jumlah entitas yang disebut soal ---
NUMWORD = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
           "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
ENTITY = (r"(?:types?|kinds?|items?|products?|goods?|jobs?|machines?|tasks?|foods?|"
          r"warehouses?|stores?|plants?|factories|facilities|centers?|centres?|"
          r"projects?|options?|routes?|shifts?|teams?|workers?|employees?|"
          r"investments?|stocks?|assets?|ingredients?|materials?|crops?|vehicles?)")
ENT_PAT = re.compile(r"\b(" + "|".join(NUMWORD) + r"|\d{1,2})\s+(?:different\s+|distinct\s+)?"
                     + ENTITY, re.I)

# --- 3) isyarat batasan di teks soal ---
CONS_PAT = re.compile(
    r"\bat least\b|\bat most\b|\bno more than\b|\bno fewer than\b|\bnot exceed\b|"
    r"\bcannot exceed\b|\bmust (?:be|not|have|include)\b|\brequires?\b|\blimited to\b|"
    r"\bavailable\b|\bcapacity\b|\bbudget of\b|\bmaximum of\b|\bminimum of\b|"
    r"\bup to\b|\bexactly\b", re.I)


def want_direction(q):
    """Arah yang DIMINTA soal. None kalau ambigu."""
    lo = q.lower()
    m = MIN_PAT.search(lo)
    x = MAX_PAT.search(lo)
    if m and not x:
        return "minimize"
    if x and not m:
        return "maximize"
    if m and x:
        return "minimize" if m.start() < x.start() else "maximize"   # yang PERTAMA
    return None


def entities(q):
    vals = []
    for m in ENT_PAT.finditer(q):
        t = m.group(1).lower()
        vals.append(NUMWORD.get(t, int(t) if t.isdigit() else 0))
    return max(vals) if vals else None


def cons_cues(q):
    return len(CONS_PAT.findall(q))


def main():
    rows = []
    for b in BENCH:
        items = load_bench(b)
        status = {json.loads(l)["i"]: json.loads(l)["status"]
                  for l in open(CACHE.format(b)) if l.strip()}
        raw = [json.loads(l) for l in open(GEN.format(b)) if l.strip()]
        gens = raw[1:] if raw and "_meta" in raw[0] else raw

        for i, it in enumerate(items):
            if i >= len(gens) or i not in status:
                continue
            st = structure(extract_code(gens[i].get("text", "")))
            if not st:
                continue
            q = it["question"]
            rows.append({
                "bench": b, "i": i, "kelas": classify(q),
                "status": status[i], "ok": status[i] == "correct",
                "want": want_direction(q), "got": st["sense"],
                "ent": entities(q), "n_var": st["n_var"],
                "cue": cons_cues(q), "n_cons": st["n_cons"],
                "vtypes": st["vtypes"],
            })

    json.dump(rows, open("logs/factors.json", "w"))
    n = len(rows)
    print(f"{n} soal dianalisis\n")

    # ---------- 1) ARAH OBJEKTIF ----------
    print("=" * 76)
    print("1) ARAH OBJEKTIF — soal minta min/maks, apakah model menuruti?")
    print("=" * 76)
    have = [r for r in rows if r["want"] and r["got"]]
    match = [r for r in have if r["want"] == r["got"]]
    miss = [r for r in have if r["want"] != r["got"]]
    print(f"  terdeteksi arahnya : {len(have)}/{n}")
    print(f"  arah COCOK         : {len(match)} ({100*len(match)/len(have):.1f}%)  "
          f"akurasi {100*sum(r['ok'] for r in match)/max(len(match),1):.1f}%")
    print(f"  arah SALAH         : {len(miss)} ({100*len(miss)/len(have):.1f}%)  "
          f"akurasi {100*sum(r['ok'] for r in miss)/max(len(miss),1):.1f}%")
    bym = Counter((r["want"], r["got"]) for r in miss)
    for k, v in bym.most_common(4):
        print(f"     soal minta {k[0]:<9} model tulis {k[1]:<9} : {v}")

    # ---------- 2) UKURAN ----------
    print("\n" + "=" * 76)
    print("2) UKURAN — entitas yang DISEBUT soal vs variabel yang DIBUAT")
    print("=" * 76)
    ee = [r for r in rows if r["ent"]]
    # n_var termasuk penampung 'obj' -> kurangi 1 utk perbandingan adil
    def gap(r):
        return (r["n_var"] - 1) - r["ent"]
    band = defaultdict(list)
    for r in ee:
        g = gap(r)
        k = ("KURANG (<-1)" if g < -1 else "pas (-1..+1)" if g <= 1 else "LEBIH (>+1)")
        band[k].append(r)
    print(f"  soal yang jumlah entitasnya terbaca: {len(ee)}")
    print(f"  {'selisih variabel':<18}{'n':>7}{'akurasi':>10}")
    for k in ["KURANG (<-1)", "pas (-1..+1)", "LEBIH (>+1)"]:
        v = band.get(k, [])
        if v:
            print(f"  {k:<18}{len(v):>7}{100*sum(r['ok'] for r in v)/len(v):>9.1f}%")

    # ---------- 3) CONSTRAINT ----------
    print("\n" + "=" * 76)
    print("3) CONSTRAINT — isyarat batasan di soal vs addCons yang ditulis")
    print("=" * 76)
    cc = [r for r in rows if r["cue"] > 0]
    band2 = defaultdict(list)
    for r in cc:
        g = r["n_cons"] - r["cue"]
        k = ("KURANG (<-1)" if g < -1 else "pas (-1..+1)" if g <= 1 else "LEBIH (>+1)")
        band2[k].append(r)
    print(f"  soal dgn isyarat batasan: {len(cc)}")
    print(f"  {'selisih constraint':<18}{'n':>7}{'akurasi':>10}")
    for k in ["KURANG (<-1)", "pas (-1..+1)", "LEBIH (>+1)"]:
        v = band2.get(k, [])
        if v:
            print(f"  {k:<18}{len(v):>7}{100*sum(r['ok'] for r in v)/len(v):>9.1f}%")

    # ---------- 4) RUMUSAN ----------
    print("\n" + "=" * 76)
    print("4) RUMUSAN — tipe variabel yang dipilih")
    print("=" * 76)
    vt = defaultdict(list)
    for r in rows:
        keys = set(r["vtypes"].keys())
        k = ("INTEGER/BINARY" if keys & {"INTEGER", "BINARY", "I", "B"}
             else "CONTINUOUS" if keys else "tak disebut (default)")
        vt[k].append(r)
    print(f"  {'tipe variabel':<24}{'n':>7}{'akurasi':>10}")
    for k, v in sorted(vt.items(), key=lambda x: -len(x[1])):
        print(f"  {k:<24}{len(v):>7}{100*sum(r['ok'] for r in v)/len(v):>9.1f}%")

    print("\n-> logs/factors.json")


if __name__ == "__main__":
    main()
