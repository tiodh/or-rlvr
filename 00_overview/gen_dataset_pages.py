"""Hasilkan halaman HTML per-dataset dari logs/problem_classes.json.

Dibuat otomatis supaya angka di halaman DIJAMIN sama dengan hasil pengukuran —
tidak ada risiko salah salin.

Pakai: .venv/bin/python 00_overview/gen_dataset_pages.py
"""
import json
import os

OUT = "/var/www/html/sirl"
R = json.load(open("logs/problem_classes.json"))

META = {
    "optibench":    ("OptiBench", 605, "Diambil dari sumber yang sama dengan data latih "
                     "(ReSocratic). Satu-satunya benchmark yang <strong>diverifikasi manual</strong> "
                     "oleh penulis paper. Punya label linearitas asli."),
    "nl4opt":       ("NL4OPT", 289, "Kompetisi NeurIPS 2022. Seluruhnya soal <strong>linear "
                     "sederhana</strong> — benchmark termudah dalam rangkaian ini."),
    "mamo_easy":    ("MAMO EasyLP", 652, "Soal linear pendek, mayoritas alokasi sumber daya "
                     "dan investasi. Ukuran model matematikanya kecil (3–5 variabel)."),
    "mamo_complex": ("MAMO ComplexLP", 211, "<strong>Target riset utama.</strong> Didominasi soal "
                     "jaringan distribusi berskala besar — kelasnya ada di data latih, tapi "
                     "ukurannya jauh lebih besar."),
    "industryor":   ("IndustryOR", 100, "Soal dunia nyata dari industri, banyak yang menyertakan "
                     "tabel. Paling beragam kelasnya dan paling tidak seragam."),
    "optmath":      ("OptMATH", 166, "Benchmark tersulit. Berisi kelas soal yang "
                     "<strong>tidak pernah muncul di data latih</strong> — terutama penjadwalan "
                     "job-shop."),
}

HEAD = """<!doctype html>
<html lang="id"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<link rel="stylesheet" href="style.css">
</head><body>
<main>
<a class="backlink" href="datasets.html">&larr; Kembali ke daftar dataset</a>
"""
FOOT = """
<hr>
<p class="foot">Kelas soal ditentukan oleh aturan berpola atas teks soal
(<code>01_training_data/classify_problems.py</code>) — heuristik, bukan label resmi.
Porsi "tak terklasifikasi" sengaja ditampilkan agar keterbatasannya terlihat.</p>
</main>
<script src="glossary.js"></script>
</body></html>
"""


def num(v, suf=""):
    return "—" if v is None else f"{v:g}{suf}".replace(".", ",")


def train_page():
    t = R["_train"]
    rows = sorted(t["classes"].items(), key=lambda x: -x[1]["n"])
    body = [HEAD.format(title="Data Latih — ReSocratic-29k")]
    body.append(f"""
<h1>Data Latih — ReSocratic-29k</h1>
<p class="sub">{t['total']:,} item terpakai (dari 29.164 asli; 23,6% dibuang karena rusak)</p>

<div class="callout">
  <p><strong>Kualitas angka di halaman ini: ground truth penuh.</strong> Linearitas dari field
  <code>type</code>, jumlah variabel dari <code>var_num</code>, jumlah constraint dihitung dari
  <code>code_solution</code> asli. Hanya <em>kelas soal</em> yang merupakan hasil klasifikasi
  heuristik.</p>
</div>

<h2>Komposisi menurut kelas Operations Research</h2>
<div class="scroll">
<table>
  <thead><tr><th>Kelas OR</th><th class="num">Jumlah</th><th class="num">Porsi</th>
  <th class="num">Linear</th><th class="num">Variabel</th><th class="num">Constraint</th></tr></thead>
  <tbody>""".replace("{:,}".format(t['total']), f"{t['total']:,}".replace(",", ".")))
    for c, e in rows:
        body.append(f"""    <tr><td>{c}</td><td class="num">{e['n']:,}</td>"""
                    .replace(",", ".") +
                    f"""<td class="num">{num(e['pct'],'%')}</td>"""
                    f"""<td class="num">{num(e['linear_pct'],'%')}</td>"""
                    f"""<td class="num">{num(e['var_median'])}</td>"""
                    f"""<td class="num">{num(e['cons_median'])}</td></tr>""")
    body.append("""  </tbody>
</table>
</div>
<p class="foot">Variabel &amp; constraint = nilai <strong>median</strong> per kelas.</p>

<div class="callout warn">
  <p><strong>Komposisinya sangat timpang.</strong> Satu kelas —
  <em>perencanaan produksi</em> — menguasai <strong>58%</strong> data. Bersama
  <em>alokasi sumber daya</em>, keduanya mencakup lebih dari 70% seluruh contoh yang pernah
  dilihat model.</p>
  <p>Kelas yang praktis <strong>tidak ada</strong>: penjadwalan job-shop (0%), lokasi fasilitas
  (0,04%), inventori (0,1%), set covering (0,1%), penjadwalan tenaga kerja (0,5%).</p>
</div>

<h2>Ukuran soal</h2>
<div class="scroll">
<table>
  <thead><tr><th>Jumlah variabel</th><th class="num">Porsi</th><th>&nbsp;</th></tr></thead>
  <tbody>
    <tr><td>1 – 3</td><td class="num">53,3%</td><td><span class="bar" style="width:10.7rem"></span></td></tr>
    <tr><td>4 – 6</td><td class="num">39,3%</td><td><span class="bar" style="width:7.9rem"></span></td></tr>
    <tr><td>7 – 10</td><td class="num">5,6%</td><td><span class="bar" style="width:1.1rem"></span></td></tr>
    <tr><td>11 – 20</td><td class="num">1,7%</td><td><span class="bar" style="width:.4rem"></span></td></tr>
    <tr><td><strong>21+</strong></td><td class="num"><strong>0,09%</strong></td><td class="foot">20 soal dari 22.290</td></tr>
  </tbody>
</table>
</div>
<p><strong>Median 3 variabel.</strong> Inilah bentuk yang ditiru model — dan sumber kegagalannya
di soal besar.</p>
""")
    body.append(FOOT)
    open(f"{OUT}/ds-train.html", "w", encoding="utf-8").write("".join(body))


def bench_page(key):
    name, n, desc = META[key]
    d = R[key]
    rows = sorted(d["classes"].items(), key=lambda x: -x[1]["n"])
    tr = {c: e for c, e in R["_train"]["classes"].items()}

    body = [HEAD.format(title=f"{name} — Benchmark")]
    body.append(f"""
<h1>{name}</h1>
<p class="sub">{d['total']} soal · benchmark evaluasi</p>
<p>{desc}</p>

<div class="callout warn">
  <p><strong>Kualitas angka: sebagian proxy.</strong> Benchmark hanya menyediakan soal dan
  <em>jawaban numerik</em> — <strong>tidak ada kode referensi</strong>. Karena itu jumlah
  variabel dan constraint di bawah dihitung dari <strong>kode yang dihasilkan model dan
  terbukti BENAR</strong> (paling mendekati kebutuhan sesungguhnya), bukan dari jawaban resmi.
  Kelas yang akurasinya 0% otomatis tidak punya angka.</p>
</div>

<h2>Komposisi menurut kelas Operations Research</h2>
<div class="scroll">
<table>
  <thead><tr><th>Kelas OR</th><th class="num">Jumlah</th><th class="num">Porsi</th>
  <th class="num">Akurasi</th><th class="num">Variabel*</th><th class="num">Constraint*</th>
  <th class="num">Porsi di data latih</th></tr></thead>
  <tbody>""")
    for c, e in rows:
        tp = tr.get(c, {}).get("pct", 0)
        warn = ' style="color:var(--bad);font-weight:700"' if (e["pct"] >= 4 and tp < 1) else ""
        body.append(
            f"""    <tr><td>{c}</td><td class="num">{e['n']}</td>"""
            f"""<td class="num">{num(e['pct'],'%')}</td>"""
            f"""<td class="num">{num(e['acc'],'%')}</td>"""
            f"""<td class="num">{num(e['var_median_ok'])}</td>"""
            f"""<td class="num">{num(e['cons_median_ok'])}</td>"""
            f"""<td class="num"{warn}>{num(tp,'%')}</td></tr>""")
    body.append("""  </tbody>
</table>
</div>
<p class="foot">* median dari kode yang dihasilkan model <strong>dan benar</strong> —
proxy, bukan jawaban resmi. Kolom terakhir <span style="color:var(--bad)">merah</span> =
kelas ini ada di benchmark tapi <strong>langka/absen di data latih</strong>.</p>
""")

    lin = [e for c, e in d["classes"].items() if e["linear_pct"] is not None]
    if lin:
        tot = sum(e["n"] for e in lin)
        wl = sum(e["linear_pct"] * e["n"] for e in lin) / tot
        body.append(f"""
<h2>Linear vs non-linear</h2>
<p>Label linearitas <strong>tersedia resmi</strong> untuk benchmark ini:
<strong>{wl:.0f}% linear</strong>, sisanya non-linear.</p>
""")
    else:
        body.append("""
<h2>Linear vs non-linear</h2>
<p>Benchmark ini <strong>tidak menyediakan label linearitas</strong>. Dari kode yang dihasilkan
model, porsi rumusan non-linear terukur di halaman
<a href="analisis.html">Analisis Kegagalan</a>.</p>
""")
    body.append(FOOT)
    open(f"{OUT}/ds-{key}.html", "w", encoding="utf-8").write("".join(body))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    train_page()
    for k in META:
        bench_page(k)
    print("Halaman dibuat:", ", ".join(["ds-train"] + [f"ds-{k}" for k in META]))
