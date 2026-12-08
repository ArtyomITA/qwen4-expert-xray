"""Expert map of Qwen4-35B-A3B per task, from llama.cpp routing traces (LLAMA_MOE_CACHE_TRACE), standard library only.

    python -I analisi_compiti.py <trace dir> <layers.csv> <out dir> [budget_MB]

Expects <trace dir>/f1-<task>-A.trace and f1-<task>-B.trace (two halves of the prompts of each task).
Decode steps only (one token per lookup). Writes to <out dir>:
  metrics.csv            per layer and task: experts covering 50/80/90/95% of the picks
  distance.csv           per layer: total variation distance between tasks and between halves of one task (noise floor)
  cache_hit.csv          static hot set built on one task (half A or B), hit rate measured on the other half of every task
  profile-<task>.json    per layer, experts sorted by share of picks (reusable hot list)
  *.svg                  charts
"""
import csv, glob, importlib.util, json, os, re, sys
from xml.sax.saxutils import escape

HERE = os.path.dirname(os.path.abspath(__file__))
TUNE = os.environ.get("MOE_TUNE", os.path.join("llama.cpp", "scripts", "moe-cache-tune.py"))
spec = importlib.util.spec_from_file_location("tune", TUNE)
tune = importlib.util.module_from_spec(spec); spec.loader.exec_module(tune)

NE, NL = 256, 40
QS = (0.5, 0.8, 0.9, 0.95)


def load(path):
    n_layer, n_used, _, records = tune.read_trace(path)
    cnt = [[0] * NE for _ in range(NL)]
    for il, nu, ids in records:
        if il >= NL or len(ids) != nu:  # MTP layer and prefill batches out
            continue
        for e in ids:
            cnt[il][e] += 1
    tokens = sum(cnt[0]) / n_used if sum(cnt[0]) else 0
    return cnt, tokens


def norm(row):
    s = sum(row); return [v / s for v in row] if s else row


def cover(row, q):
    p = sorted(norm(row), reverse=True); acc = 0
    for i, v in enumerate(p, 1):
        acc += v
        if acc >= q - 1e-12: return i
    return NE


def tvd(a, b):
    return 0.5 * sum(abs(x - y) for x, y in zip(norm(a), norm(b)))


def hot_set(cnt, size, budget):
    """Experts by picks per MB, globally across layers, until the budget is full (a static pinned set)."""
    items = sorted(((cnt[l][e] / (size[l] / NE), l, e) for l in range(NL) for e in range(NE) if cnt[l][e]), reverse=True)
    left, s = budget, set()
    for _, l, e in items:
        mb = size[l] / NE
        if mb <= left: left -= mb; s.add((l, e))
    return s


def hit(s, cnt):
    tot = sum(map(sum, cnt))
    return sum(cnt[l][e] for l, e in s) / tot if tot else 0


# ---------------- charts (style of the GTX 1080 guide) ----------------
GREEN, TEXT, MUTED, BG1, BG2 = "#76b900", "#e6edf3", "#8b949e", "#0b0e11", "#151a20"
COL = {"coding": "#76b900", "chat": "#5aa0d6", "matematica": "#e3b341", "math": "#e3b341", "codice": "#c792ea", "code": "#c792ea"}
NAME = {"coding": "coding (thinking)", "chat": "chat", "matematica": "math", "codice": "code (no thinking)", "math": "math", "code": "code (no thinking)"}
FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"


def svg(w, h, title, body):
    out = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="{escape(title)}">'
           f'<title>{escape(title)}</title><defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{BG1}"/>'
           f'<stop offset="1" stop-color="{BG2}"/></linearGradient></defs><rect width="{w}" height="{h}" rx="14" fill="url(#bg)"/>' + body + "</svg>")
    assert chr(0x2014) not in out and chr(0x2013) not in out
    return out


def t(x, y, s, size=13, fill=TEXT, anchor="start", weight="400"):
    return f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{escape(s)}</text>'


def line_chart(title, sub, series, ymax, ylabel, path, dashed=()):
    w, h, x0, y0, pw, ph = 1000, 440, 70, 112, 880, 270
    o = [t(32, 40, title, 22, weight="700"), t(32, 64, sub, 14, MUTED)]
    for k in range(5):
        y = y0 + ph - ph * k / 4
        o.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0 + pw}" y2="{y:.1f}" stroke="#2b323a"/>')
        o.append(t(x0 - 8, y + 4, f"{ymax * k / 4:g}", 11, MUTED, "end"))
    for l in range(0, NL, 3):
        o.append(t(x0 + pw * l / (NL - 1), y0 + ph + 18, str(l), 11, MUTED, "middle"))
    o.append(t(x0 + pw / 2, h - 12, "layer (every 4th is sparse attention: 3, 7, 11, ...)", 12, MUTED, "middle"))
    o.append(t(16, y0 + ph / 2, ylabel, 12, MUTED, "middle").replace("<text ", f'<text transform="rotate(-90 16 {y0 + ph / 2})" '))
    lx = x0
    for name, (vals, col) in series.items():
        pts = " ".join(f"{x0 + pw * l / (NL - 1):.1f},{y0 + ph - ph * min(v, ymax) / ymax:.1f}" for l, v in enumerate(vals))
        dash = ' stroke-dasharray="6 5"' if name in dashed else ""
        o.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.5"{dash}/>')
        o.append(f'<rect x="{lx}" y="{y0 - 26}" width="14" height="4" fill="{col}"/>' + t(lx + 20, y0 - 20, name, 12))
        lx += 30 + 8 * len(name) + 20
    open(path, "w", encoding="utf-8", newline="\n").write(svg(w, h, title, "".join(o)))


def heatmap(title, sub, grid, path, diverging=False, xlabel="expert id 0 to 255 (rows: layers 0 to 39)"):
    cw, ch, x0, y0 = 3.5, 9, 60, 84
    w, h = int(x0 + NE * cw + 40), int(y0 + NL * ch + 50)
    o = [t(32, 36, title, 20, weight="700"), t(32, 60, sub, 13, MUTED)]
    m = max(abs(v) for r in grid for v in r) or 1
    for l in range(NL):
        if l % 4 == 0: o.append(t(x0 - 8, y0 + l * ch + 8, str(l), 9, MUTED, "end"))
        for e in range(NE):
            v = grid[l][e] / m
            if abs(v) < 0.02: continue
            col = ("#76b900" if v > 0 else "#5aa0d6") if diverging else GREEN
            o.append(f'<rect x="{x0 + e * cw:.1f}" y="{y0 + l * ch}" width="{cw:.1f}" height="{ch - 1}" fill="{col}" opacity="{min(1, abs(v)) ** 0.6:.2f}"/>')
    o.append(t(x0 + NE * cw / 2, h - 14, xlabel, 12, MUTED, "middle"))
    open(path, "w", encoding="utf-8", newline="\n").write(svg(w, h, title, "".join(o)))


def main():
    tdir, csv_p, out = sys.argv[1], sys.argv[2], sys.argv[3]
    budget = float(sys.argv[4]) if len(sys.argv) > 4 else 2900.0
    os.makedirs(out, exist_ok=True)
    size = {int(r["layer"]): float(r["experts_mb"]) for r in csv.DictReader(open(csv_p)) if int(r["layer"]) < NL}
    tasks = sorted({re.match(r"f1-(.+)-[AB]\.trace$", os.path.basename(p)).group(1) for p in glob.glob(os.path.join(tdir, "f1-*-[AB].trace"))})
    H = {(k, s): load(os.path.join(tdir, f"f1-{k}-{s}.trace")) for k in tasks for s in "AB"}
    full = {k: [[H[(k, "A")][0][l][e] + H[(k, "B")][0][l][e] for e in range(NE)] for l in range(NL)] for k in tasks}
    for k in tasks:
        print(f"{k}: {H[(k, 'A')][1]:.0f} + {H[(k, 'B')][1]:.0f} decode tokens")

    with open(os.path.join(out, "metrics.csv"), "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["layer", "task"] + [f"experts_{int(q * 100)}pct" for q in QS])
        for l in range(NL):
            for k in tasks: wr.writerow([l, k] + [cover(full[k][l], q) for q in QS])

    pairs = [(a, b) for i, a in enumerate(tasks) for b in tasks[i + 1:]]
    within = {k: [tvd(H[(k, "A")][0][l], H[(k, "B")][0][l]) for l in range(NL)] for k in tasks}
    between = {(a, b): [sum(tvd(H[(a, x)][0][l], H[(b, y)][0][l]) for x in "AB" for y in "AB") / 4 for l in range(NL)] for a, b in pairs}
    with open(os.path.join(out, "distance.csv"), "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["layer"] + [f"within_{k}" for k in tasks] + [f"{a}_vs_{b}" for a, b in pairs])
        for l in range(NL): wr.writerow([l] + [f"{within[k][l]:.4f}" for k in tasks] + [f"{between[p][l]:.4f}" for p in pairs])

    rows = []
    for src in tasks:
        for dst in tasks:
            h = [hit(hot_set(H[(src, a)][0], size, budget), H[(dst, b)][0]) for a, b in (("A", "B"), ("B", "A"))]
            rows.append((src, dst, sum(h) / 2))
    allp = [[sum(H[(k, "A")][0][l][e] for k in tasks) for e in range(NE)] for l in range(NL)]
    allh = sum(hit(hot_set(allp, size, budget), H[(k, "B")][0]) for k in tasks) / len(tasks)
    with open(os.path.join(out, "cache_hit.csv"), "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["built_on", "measured_on", f"hit_rate_static_{budget:.0f}MB"])
        for r in rows: wr.writerow([r[0], r[1], f"{r[2]:.4f}"])
        wr.writerow(["all_tasks_half_A", "each_task_half_B_mean", f"{allh:.4f}"])

    for k in tasks:
        tok = H[(k, "A")][1] + H[(k, "B")][1]
        prof = {"model": "Qwen4-35B-A3B", "task": k, "decode_tokens": round(tok),
                "layers": [{"layer": l, "experts": [[e, round(v, 6)] for e, v in sorted(enumerate(norm(full[k][l])), key=lambda x: -x[1]) if v > 0]} for l in range(NL)]}
        json.dump(prof, open(os.path.join(out, f"profile-{k}.json"), "w"), separators=(",", ":"))

    print(f"\n{'task':12} " + " ".join(f"{int(q * 100)}%:avg" for q in QS))
    for k in tasks:
        print(f"{k:12} " + " ".join(f"{sum(cover(full[k][l], q) for l in range(NL)) / NL:6.1f}" for q in QS))
    print("\ndistance between tasks vs noise floor (mean TVD over layers):")
    for k in tasks: print(f"  within {k:12} {sum(within[k]) / NL:.3f}")
    for p in pairs: print(f"  {p[0]} vs {p[1]:12} {sum(between[p]) / NL:.3f}")
    print(f"\nstatic hot set of {budget:.0f} MB, built on one half, measured on the other half:")
    for r in rows: print(f"  {r[0]:12} -> {r[1]:12} {r[2] * 100:5.1f}%")
    print(f"  all tasks    -> each       {allh * 100:5.1f}%")

    line_chart("How many experts each layer needs", "experts (of 256) that cover 80% of the routing picks, decode only",
               {NAME.get(k, k): ([cover(full[k][l], 0.8) for l in range(NL)], COL.get(k, MUTED)) for k in tasks}, 256, "experts", os.path.join(out, "concentration.svg"))
    main_pairs = [p for p in pairs if "code" not in p and "codice" not in p]
    main_tasks = [k for k in tasks if k not in ("code", "codice")]
    ser = {f"{NAME.get(a, a)} vs {NAME.get(b, b)}": (between[(a, b)], c) for (a, b), c in zip(main_pairs, ["#76b900", "#e3b341", "#c792ea"])}
    ser["same task, other prompts (noise)"] = ([sum(within[k][l] for k in main_tasks) / len(main_tasks) for l in range(NL)], MUTED)
    cx = next((k for k in tasks if k in ("code", "codice")), None)
    if cx and "coding" in tasks:
        pr = tuple(sorted(("coding", cx)))
        line_chart("Thinking about code vs writing it", "same coding prompts: reasoning on (thinking) against reasoning off (the model writes the code at once)",
                   {"thinking vs writing": (between[pr], "#c792ea"), "same mode, other prompts (noise)": ([(within["coding"][l] + within[cx][l]) / 2 for l in range(NL)], MUTED)},
                   1.0, "distance", os.path.join(out, "thinking-vs-writing.svg"), dashed=("same mode, other prompts (noise)",))
    line_chart("Do tasks use different experts?", "total variation distance of the routing per layer; above the grey line = a real difference",
               ser, 1.0, "distance", os.path.join(out, "task-distance.svg"), dashed=("same task, other prompts (noise)",))
    others = [k for k in tasks if k in ("chat", "matematica", "math")]
    if "coding" in tasks and others:
        def rest(half, l):  # mean share of chat and math in one half
            return [sum(norm(H[(k, half)][0][l])[e] for k in others) / len(others) for e in range(NE)]
        diff = []
        for l in range(NL):
            d = [c - r for c, r in zip(norm(full["coding"][l]), [sum(norm(full[k][l])[e] for k in others) / len(others) for e in range(NE)])]
            diff.append(sorted(d, reverse=True))  # expert ids carry no order: sort each layer by how much it leans to code
        heatmap("Every layer has experts that work mostly for code", "each row is a layer, experts sorted from most code-leaning (green, left) to most chat/math-leaning (blue, right)",
                diff, os.path.join(out, "heatmap-coding-vs-rest.svg"), diverging=True, xlabel="experts of each layer, sorted by how much more coding uses them than chat and math")
        # specialists: share in coding >= 3x chat/math and above uniform, chosen on half A, checked on half B (>= 2x)
        spec, kept = [], []
        for l in range(NL):
            ca, ra, cb, rb = norm(H[("coding", "A")][0][l]), rest("A", l), norm(H[("coding", "B")][0][l]), rest("B", l)
            s = [e for e in range(NE) if ca[e] >= 1 / NE and ca[e] >= 3 * max(ra[e], 1e-9)]
            spec.append(len(s)); kept.append(sum(1 for e in s if cb[e] >= 2 * max(rb[e], 1e-9)))
        rep = sum(kept) / max(sum(spec), 1)
        with open(os.path.join(out, "specialists.csv"), "w", newline="") as f:
            wr = csv.writer(f); wr.writerow(["layer", "code_specialists_half_A", "still_specialists_half_B"])
            for l in range(NL): wr.writerow([l, spec[l], kept[l]])
        print(f"\ncode specialists (>=3x on half A, >=2x on half B): {sum(spec)} found, {sum(kept)} confirmed ({rep * 100:.0f}%)")
        line_chart("Code specialists in every layer", f"experts used 3x more by coding than by chat and math (half A), and still 2x on other prompts (half B): {rep * 100:.0f}% confirmed",
                   {"found on half A": (spec, MUTED), "confirmed on half B": (kept, GREEN)}, max(8, (max(spec) + 7) // 8 * 8), "experts", os.path.join(out, "code-specialists.svg"), dashed=("found on half A",))


if __name__ == "__main__":
    main()
