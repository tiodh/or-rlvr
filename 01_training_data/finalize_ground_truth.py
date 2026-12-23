"""
Kunci jawaban FINAL — dataset TIDAK diubah.

PRINSIP (keputusan user, 2026-07-13):
  Kunci jawaban HARUS berasal dari kode contoh ReSocratic APA ADANYA.
  Memodifikasi kode contoh lalu memakai hasilnya = kunci buatan kita, bukan
  buatan ReSocratic. Itu tidak sah secara metodologis.

  Tambalan `obj lb=0 -> -inf` TIDAK dipakai sebagai perbaikan.
  Ia dipakai sebagai DETEKTOR ill-posed:

    jalankan APA ADANYA  ->  kunci kandidat   (satu-satunya sumber kunci)
    jalankan lb DIBEBASKAN -> pembanding      (dibuang setelah dipakai)

    sama  -> batas buatan lb=0 TIDAK menempel di optimum
             -> yang menahan jawaban adalah constraint dari SOAL
             -> model sehat, kunci DIPERCAYA.
    beda  -> batas buatan lb=0 yang menahan jawabannya, bukan soal
             -> model ill-posed (constraint hilang / biaya bisa negatif tanpa batas)
             -> kunci TAK BISA DIPERTANGGUNGJAWABKAN, apa pun angkanya. BUANG.

  Kenapa kriteria ini benar: di model yang dirumuskan dengan baik, `obj` cuma
  WADAH nilai objektif. Batas buatan pada wadah TIDAK BOLEH PERNAH aktif di titik
  optimum. Kalau ia aktif, jawabannya ditentukan oleh artefak kode, bukan oleh soal.

  Contoh nyata (item 9197): biaya = (0.5 - 0.0001*TechS) * TruckS * 500000, dan
  TechS boleh sampai 1e6 -> biaya jadi NEGATIF tanpa batas. Kunci "0.0" itu dinding
  lb; kunci "-1.86e13" itu jawaban matematis untuk model yang rusak. KEDUANYA bukan
  jawaban soal. Item ini harus dibuang, bukan "diperbaiki".

CATATAN: fix segfault di SCIP_TEMPLATE TETAP dipakai -- itu bug di ALAT UKUR KITA
(hasil yang sudah benar hilang di buffer), bukan di dataset.

Input : data/backup_2026-07-12_gt_no-objfix.jsonl  (APA ADANYA  -> sumber kunci)
        data/resocratic_29k_gt.jsonl               (lb bebas    -> detektor saja)
Output: data/resocratic_29k_final.json             (data + kolom answer, hanya yg lolos)
        data/gt_final_audit.json                   (jejak keputusan tiap item)
"""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SRC = "data/resocratic_29k.json"
AS_IS = "data/backup_2026-07-12_gt_no-objfix.jsonl"   # kode contoh APA ADANYA
PROBE = "data/resocratic_29k_gt.jsonl"                # lb dibebaskan (detektor)
OUT = "data/resocratic_29k_final.json"
AUDIT = "data/gt_final_audit.json"

SCIP_INF = 1e19
REL_TOL = 1e-6

# Ambang besaran absurd. Data nyata: 99,6% kunci < 1e9; median 2.000.
# Yang >= 1e12 (16 item, sampai 1,06e18) adalah model NYARIS-unbounded yang
# kebetulan berhenti di angka hingga -- lolos ambang infinity (1e19) tapi jelas
# bukan jawaban soal bisnis.
ABSURD = 1e12

# File hasil probe "apakah solusinya degenerat" (semua variabel keputusan = 0).
DEGEN = "data/gt_degenerate.jsonl"


def load(p):
    d = {}
    with open(p) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                d[r["i"]] = r
    return d


def same(a, b) -> bool:
    if a is None or b is None:
        return False
    return abs(a - b) / max(abs(a), abs(b), 1.0) < REL_TOL


def main():
    data = json.load(open(SRC))
    asis = load(AS_IS)
    probe = load(PROBE)

    # Probe degenerat (03_rlvr/probe_degenerate.py). Opsional: kalau belum ada,
    # filter degenerat dilewati -- tapi diperingatkan keras, karena tanpa ini
    # kunci seperti "kotak berukuran nol, biaya 0" akan lolos.
    degen = {}
    if os.path.exists(DEGEN):
        degen = load(DEGEN)
    else:
        print("!! PERINGATAN: data/gt_degenerate.jsonl belum ada -> filter DEGENERAT")
        print("   DILEWATI. Jalankan dulu: .venv/bin/python 03_rlvr/probe_degenerate.py\n")

    reasons = Counter()
    keep, audit = [], []

    for i, item in enumerate(data):
        a, p = asis.get(i), probe.get(i)
        if not a or not p:
            reasons["tak ada data"] += 1
            audit.append({"i": i, "keep": False, "why": "tak ada data"})
            continue

        # 1) Kunci HANYA dari eksekusi apa adanya.
        if a["status"] != "ok":
            reasons[f'apa-adanya: {a["status"]}'] += 1
            audit.append({"i": i, "keep": False, "why": f'as-is {a["status"]}'})
            continue

        ans = a["answer"]

        # 2) Infinity SCIP menyamar jadi "optimal" -> bukan kunci.
        if ans is None or abs(ans) >= SCIP_INF:
            reasons["apa-adanya: objval = infinity"] += 1
            audit.append({"i": i, "keep": False, "why": "infinity"})
            continue

        # 3) DETEKTOR: apakah batas buatan lb=0 menempel di optimum?
        if p["status"] != "ok":
            # lb dibebaskan -> model ternyata unbounded/infeasible.
            # Berarti lb=0 lah yang selama ini "menyelamatkan"-nya. Ill-posed.
            reasons[f'ill-posed: lb bebas -> {p["status"]}'] += 1
            audit.append({"i": i, "keep": False,
                          "why": f'lb-free {p["status"]}', "as_is": ans})
            continue

        if not same(ans, p["answer"]):
            reasons["ill-posed: jawaban berubah saat lb bebas"] += 1
            audit.append({"i": i, "keep": False, "why": "lb binding",
                          "as_is": ans, "lb_free": p["answer"]})
            continue

        # 4) DEGENERAT: optimum tercapai dgn SEMUA variabel keputusan = 0.
        #    Mis. "rancang kotak, minimalkan biaya bahan" -> s=0, h=0, biaya=0.
        #    Kotaknya berukuran NOL. Kunci ini mengajari model bahwa "tidak
        #    melakukan apa-apa" = jawaban sempurna. Reward hacking di kuncinya.
        #    Diuji: 5/5 item ber-kunci 0.0 -> semuanya degenerat.
        dg = degen.get(i)
        if dg and dg.get("degenerate") is True:
            reasons["degenerat: semua variabel = 0"] += 1
            audit.append({"i": i, "keep": False, "why": "degenerate",
                          "as_is": ans, "n_vars": dg.get("n_vars")})
            continue

        # 5) BESARAN ABSURD: 99,6% kunci < 1e9, median 2.000. Yang >= 1e12 adalah
        #    model nyaris-unbounded yang kebetulan berhenti di angka hingga --
        #    lolos ambang infinity (1e19) tapi jelas bukan jawaban soal bisnis.
        if abs(ans) >= ABSURD:
            reasons[f"besaran absurd (>= {ABSURD:.0g})"] += 1
            audit.append({"i": i, "keep": False, "why": "absurd", "as_is": ans})
            continue

        # LOLOS: kunci = hasil APA ADANYA (bukan hasil probe).
        rec = dict(item)
        rec["answer"] = ans
        keep.append(rec)
        reasons["LOLOS"] += 1
        audit.append({"i": i, "keep": True, "answer": ans})

    n = len(data)
    print("=" * 70)
    print(f"KUNCI FINAL — dataset TIDAK diubah, kunci = eksekusi apa adanya")
    print("=" * 70)
    for k, v in reasons.most_common():
        print(f"  {k:<42}{v:>7}  {100*v/n:>5.1f}%")
    print("-" * 70)
    print(f"  {'DIPAKAI UNTUK TRAINING':<42}{len(keep):>7}  {100*len(keep)/n:>5.1f}%")

    zeros = sum(1 for r in keep if r["answer"] == 0.0)
    negs = sum(1 for r in keep if r["answer"] < 0)
    print(f"\n  di antaranya answer == 0.0 : {zeros} "
          f"(sudah lolos detektor -> nol yang SAH)")
    print(f"  di antaranya answer negatif: {negs}")

    with open(OUT, "w") as f:
        json.dump(keep, f)
    with open(AUDIT, "w") as f:
        json.dump(audit, f)
    print(f"\n-> {OUT}   ({len(keep)} item)")
    print(f"-> {AUDIT} (jejak keputusan tiap item, bisa diaudit)")


if __name__ == "__main__":
    main()
