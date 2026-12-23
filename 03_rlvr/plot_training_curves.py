"""
Ekstrak data training-curve -> CSV per-step + grafik SVG (tanpa matplotlib).

Sumber:
  SFT    : checkpoints/{sft_instruct,sft_instruct_clean}/checkpoint-*/trainer_state.json
  RLVR R0: checkpoints/rlvr_instruct_graded/checkpoint-1000/trainer_state.json (TRL GRPO)
  R1/R2  : checkpoints/rlvr_ablation_{r1,r2}/diagnostics.jsonl (diagnostik custom)

Output:
  logs/curves/*.csv   (per-step, untuk paper)
  logs/curves/*.svg   (grafik vektor)
"""
import csv
import glob
import json
import os

OUT = "logs/curves"
PAL = ["#2f9e5e", "#c0552b", "#3a76c4", "#8a4fbf"]
AXIS = "#888888"


# ---------- loaders ----------
def latest_state(base):
    cps = glob.glob(f"{base}/checkpoint-*/trainer_state.json")
    if not cps:
        return None
    cps.sort(key=lambda p: int(p.split("checkpoint-")[1].split("/")[0]))
    return json.load(open(cps[-1]))


def load_diag(path):
    return [json.loads(l) for l in open(path) if l.strip()]


# ---------- SVG chart ----------
def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def line_chart(fname, title, series, xlabel, ylabel,
               xmax=None, ymin=0.0, ymax=None, ypct=False):
    title, xlabel, ylabel = esc(title), esc(xlabel), esc(ylabel)
    for s in series:
        s["label"] = esc(s["label"])
    W, H, ml, mr, mt, mb = 780, 400, 66, 168, 44, 52
    pw, ph = W - ml - mr, H - mt - mb
    xs = [x for s in series for x, _ in s["pts"]]
    ys = [y for s in series for _, y in s["pts"]]
    x0, x1 = 0, (xmax or max(xs))
    y0 = 0.0 if ymin is not None else min(ys)
    y1 = ymax or max(ys) * 1.08
    if y1 == y0:
        y1 = y0 + 1

    def sx(x): return ml + pw * (x - x0) / (x1 - x0 or 1)
    def sy(y): return mt + ph * (1 - (y - y0) / (y1 - y0 or 1))

    e = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
         f'font-family="ui-sans-serif,system-ui,sans-serif" font-size="12">']
    # gradient defs (area fill utk chart 1-seri)
    e.append("<defs>")
    for i, s in enumerate(series):
        c = s.get("color", PAL[i % len(PAL)])
        e.append(f'<linearGradient id="g{i}" x1="0" y1="0" x2="0" y2="1">'
                 f'<stop offset="0%" stop-color="{c}" stop-opacity="0.28"/>'
                 f'<stop offset="100%" stop-color="{c}" stop-opacity="0.02"/></linearGradient>')
    e.append("</defs>")
    # bg plot-area halus
    e.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" rx="6" '
             f'fill="{AXIS}" fill-opacity="0.035"/>')
    e.append(f'<text x="{ml}" y="24" font-size="15" font-weight="700" '
             f'fill="{AXIS}">{title}</text>')
    # y gridlines + ticks
    for k in range(6):
        yy = y0 + (y1 - y0) * k / 5
        py = sy(yy)
        e.append(f'<line x1="{ml}" y1="{py:.1f}" x2="{ml+pw}" y2="{py:.1f}" '
                 f'stroke="{AXIS}" stroke-opacity="0.18"/>')
        lbl = f"{yy:.0f}%" if ypct else (f"{yy:.3f}" if y1 <= 2 else f"{yy:.0f}")
        e.append(f'<text x="{ml-8}" y="{py+4:.1f}" text-anchor="end" '
                 f'fill="{AXIS}">{lbl}</text>')
    # x ticks
    for k in range(6):
        xx = x0 + (x1 - x0) * k / 5
        px = sx(xx)
        e.append(f'<text x="{px:.1f}" y="{mt+ph+20}" text-anchor="middle" '
                 f'fill="{AXIS}">{xx:.0f}</text>')
    # axes
    e.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="{AXIS}" stroke-opacity="0.5"/>')
    e.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="{AXIS}" stroke-opacity="0.5"/>')
    e.append(f'<text x="{ml+pw/2:.0f}" y="{H-12}" text-anchor="middle" fill="{AXIS}">{xlabel}</text>')
    e.append(f'<text x="18" y="{mt+ph/2:.0f}" text-anchor="middle" fill="{AXIS}" '
             f'transform="rotate(-90 18 {mt+ph/2:.0f})">{ylabel}</text>')
    # series + legend
    single = len(series) == 1
    for i, s in enumerate(series):
        c = s.get("color", PAL[i % len(PAL)])
        P = s["pts"]
        coords = [(sx(x), sy(y)) for x, y in P]
        pts = " ".join(f"{px:.1f},{py:.1f}" for px, py in coords)
        # area fill (hanya kalau 1 seri, biar tak saling tumpuk)
        if single and coords:
            base = mt + ph
            area = (f"M {coords[0][0]:.1f},{base:.1f} "
                    + " ".join(f"L {px:.1f},{py:.1f}" for px, py in coords)
                    + f" L {coords[-1][0]:.1f},{base:.1f} Z")
            e.append(f'<path d="{area}" fill="url(#g{i})"/>')
        e.append(f'<polyline fill="none" stroke="{c}" stroke-width="2.4" '
                 f'stroke-linejoin="round" stroke-linecap="round" points="{pts}"/>')
        # titik ujung + nilai akhir
        if coords:
            ex, ey = coords[-1]
            ev = P[-1][1]
            e.append(f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="3.6" fill="{c}" '
                     f'stroke="#fff" stroke-width="1.2"/>')
            vlbl = f"{ev:.0f}%" if ypct else (f"{ev:.3f}" if y1 <= 2 else f"{ev:.0f}")
            e.append(f'<text x="{ex+7:.1f}" y="{ey-7:.1f}" font-size="11" '
                     f'font-weight="700" fill="{c}">{vlbl}</text>')
        ly = mt + 8 + i * 22
        e.append(f'<line x1="{ml+pw+16}" y1="{ly}" x2="{ml+pw+40}" y2="{ly}" '
                 f'stroke="{c}" stroke-width="3.5" stroke-linecap="round"/>')
        e.append(f'<text x="{ml+pw+46}" y="{ly+4}" fill="{AXIS}">{s["label"]}</text>')
    e.append("</svg>")
    with open(f"{OUT}/{fname}", "w") as f:
        f.write("\n".join(e))
    print(f"  -> {OUT}/{fname}")


def smooth(pts, w=25):
    """Moving-average pada nilai y (untuk grafik; CSV tetap mentah)."""
    if len(pts) < w:
        return pts
    xs = [x for x, _ in pts]; ys = [y for _, y in pts]
    out = []
    for i in range(len(ys)):
        a, b = max(0, i - w // 2), min(len(ys), i + w // 2 + 1)
        out.append((xs[i], sum(ys[a:b]) / (b - a)))
    return out


def write_csv(fname, header, rows):
    with open(f"{OUT}/{fname}", "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    print(f"  -> {OUT}/{fname}")


def main():
    os.makedirs(OUT, exist_ok=True)

    # ===== 1. SFT loss =====
    print("[SFT]")
    sft = {}
    for tag, base in [("instruct", "checkpoints/sft_instruct"),
                      ("clean", "checkpoints/sft_instruct_clean")]:
        d = latest_state(base)
        if not d:
            continue
        pts = [(e["step"], e["loss"]) for e in d["log_history"] if "loss" in e]
        evals = [(e["step"], e["eval_loss"]) for e in d["log_history"] if "eval_loss" in e]
        sft[tag] = {"pts": pts, "eval": evals}
    if sft:
        series = [{"label": f"SFT {t} (train)", "pts": v["pts"]} for t, v in sft.items()]
        line_chart("sft_loss.svg", "SFT — training loss", series,
                   "step", "loss", ymax=0.5)
        rows = []
        for t, v in sft.items():
            for st, ls in v["pts"]:
                rows.append([t, st, f"{ls:.5f}", ""])
            for st, el in v["eval"]:
                rows.append([t, st, "", f"{el:.5f}"])
        rows.sort(key=lambda r: (r[0], int(r[1])))
        write_csv("sft_loss.csv", ["run", "step", "train_loss", "eval_loss"], rows)

    # ===== 2. RLVR R0 (TRL GRPO) =====
    print("[RLVR R0]")
    d = latest_state("checkpoints/rlvr_instruct_graded")
    if d:
        lh = d["log_history"]
        def col(k): return [(e["step"], e[k]) for e in lh if k in e]
        line_chart("rlvr_r0_reward.svg", "RLVR R0 — graded reward (mean)",
                   [{"label": "reward mean", "pts": col("reward")}],
                   "step", "reward", ymax=1.0)
        line_chart("rlvr_r0_dynamics.svg", "RLVR R0 — completion length & entropy",
                   [{"label": "mean completion len", "pts": col("completions/mean_length"),
                     "color": PAL[2]}],
                   "step", "tokens")
        keys = ["reward", "reward_std", "loss", "entropy", "frac_reward_zero_std",
                "completions/mean_length", "grad_norm", "step_time"]
        rows = [[e["step"]] + [e.get(k, "") for k in keys] for e in lh]
        write_csv("rlvr_r0_curve.csv", ["step"] + keys, rows)

    # ===== 3. RLVR R1/R2 diagnostics =====
    print("[RLVR R1/R2]")
    diag = {}
    for tag in ["r1", "r2"]:
        p = f"checkpoints/rlvr_ablation_{tag}/diagnostics.jsonl"
        if os.path.exists(p):
            diag[tag] = load_diag(p)
    if diag:
        def d_col(recs, k): return smooth([(r["step"], r[k]) for r in recs if k in r])
        # correct_rate R1 vs R2 (smoothed)
        series = []
        for i, (tag, recs) in enumerate(diag.items()):
            series.append({"label": f"correct% {tag.upper()}", "pts": d_col(recs, "correct_rate"),
                           "color": PAL[i]})
        line_chart("rlvr_ablation_correct.svg", "RLVR R1/R2 — correct-rate (smoothed)",
                   series, "step generasi", "correct %", ymax=100, ypct=True)
        # exec + grad_group (pakai R1, smoothed)
        r1 = diag.get("r1") or list(diag.values())[0]
        line_chart("rlvr_ablation_diag.svg", "RLVR R1 — exec, correct, grad-group (smoothed)",
                   [{"label": "exec %", "pts": d_col(r1, "exec_rate"), "color": PAL[0]},
                    {"label": "correct %", "pts": d_col(r1, "correct_rate"), "color": PAL[2]},
                    {"label": "grad-group %", "pts": d_col(r1, "grad_group_pct"), "color": PAL[1]}],
                   "step generasi", "%", ymax=100, ypct=True)
        for tag, recs in diag.items():
            rows = [[r["step"], r.get("exec_rate", ""), r.get("correct_rate", ""),
                     r.get("grad_group_pct", ""), r.get("reward_mean", "")] for r in recs]
            write_csv(f"rlvr_ablation_{tag}_diag.csv",
                      ["step", "exec_rate", "correct_rate", "grad_group_pct", "reward_mean"], rows)

    print("\nselesai.")


if __name__ == "__main__":
    main()
