"""
Paper-ready figures and tables from your YOLO training runs.

Install once:   py -3.12 -m pip install matplotlib pandas
Run:            py -3.12 plot_paper_figures.py

Reads  : runs_compare/<model>/results.csv and model_costs.csv (from model_costs.py)
Writes : paper_figures/*.png (300 dpi) + *.pdf (vector, best for LaTeX/Word)
         paper_figures/analysis_table.csv and analysis_table.tex
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# ---------------- EDIT THESE ----------------
RUNS = Path("C:/Users/daksh/CVIPPROJECT/runs_compare")
OUT = Path("C:/Users/daksh/CVIPPROJECT/paper_figures")
COSTS = Path("C:/Users/daksh/CVIPPROJECT/model_costs.csv")  # made by model_costs.py
# --------------------------------------------

OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 100,
})

# colour-blind-safe colours (Okabe-Ito)
SIZE_NAME = {"n": "Nano", "t": "Nano", "s": "Small", "m": "Medium"}
SIZE_COLOR = {"Nano": "#0072B2", "Small": "#E69F00", "Medium": "#009E73"}
LINE_COLORS = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7",
               "#56B4E9", "#6A3D9A", "#000000", "#999999", "#882255"]
MARKERS = {"Nano": "o", "Small": "s", "Medium": "^"}

MAP = "metrics/mAP50-95(B)"
MAP50 = "metrics/mAP50(B)"
PREC = "metrics/precision(B)"
REC = "metrics/recall(B)"


def pretty(name):
    if name.startswith("yolov"):
        return name.replace("yolov", "YOLOv", 1)
    return name.replace("yolo", "YOLO", 1)


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("saved", stem)


# ---------- load every finished run ----------
curves, rows = {}, []
for d in sorted(RUNS.iterdir()):
    f = d / "results.csv"
    if not f.exists():
        continue
    df = pd.read_csv(f)
    df.columns = [c.strip() for c in df.columns]
    if MAP not in df.columns:
        continue
    curves[d.name] = df
    b = df.loc[df[MAP].idxmax()]
    rows.append({
        "model": d.name,
        "label": pretty(d.name),
        "size": SIZE_NAME.get(d.name[-1], "Other"),
        "base": d.name[:-1],
        "epochs": len(df),
        "best_epoch": int(b["epoch"]),
        "precision": b[PREC], "recall": b[REC],
        "mAP50": b[MAP50], "mAP50-95": b[MAP],
    })

if not rows:
    raise SystemExit(f"No results.csv files found under {RUNS}")
res = pd.DataFrame(rows).sort_values("mAP50-95", ascending=False).reset_index(drop=True)
print(res[["label", "size", "mAP50", "mAP50-95"]])
PRESENT = [k for k in SIZE_COLOR if k in set(res["size"])]  # sizes actually trained

# ---------- cost numbers from model_costs.py ----------
has_eff = False
if COSTS.exists():
    c = pd.read_csv(COSTS)
    c = c.rename(columns={"params_M_fused": "params_M", "GFLOPs_fused": "GFLOPs",
                          "inference_ms": "latency_ms"})
    c = c[["model", "params_M", "GFLOPs", "latency_ms", "total_ms"]]
    res = res.merge(c, on="model", how="left")
    has_eff = True
else:
    print(f"[note] {COSTS} not found: run model_costs.py first for the efficiency figure")


def pareto(xs, ys):
    """Points not beaten on both axes (lower x is better, higher y is better)."""
    pts = sorted(zip(xs, ys))
    front, best = [], -1e9
    for x, y in pts:
        if y > best:
            front.append((x, y))
            best = y
    return front


# ---------- Fig 1: accuracy bars ----------
fig, ax = plt.subplots(figsize=(7.5, 3.6))
x = range(len(res))
w = 0.38
for i, r in res.iterrows():
    c = SIZE_COLOR.get(r["size"], "#999999")
    ax.bar(i - w / 2, r["mAP50-95"], w, color=c)
    ax.bar(i + w / 2, r["mAP50"], w, color=c, alpha=0.4)
    ax.text(i - w / 2, r["mAP50-95"] + 0.004, f"{r['mAP50-95']:.3f}",
            ha="center", fontsize=7)
    ax.text(i + w / 2, r["mAP50"] + 0.004, f"{r['mAP50']:.3f}",
            ha="center", fontsize=7)
ax.set_xticks(list(x))
ax.set_xticklabels(res["label"], rotation=35, ha="right")
ax.set_ylabel("Score (validation set)")
ax.set_ylim(0, res["mAP50"].max() + 0.08)
handles = [plt.Rectangle((0, 0), 1, 1, color=SIZE_COLOR[k]) for k in PRESENT]
handles += [plt.Rectangle((0, 0), 1, 1, color="grey"),
            plt.Rectangle((0, 0), 1, 1, color="grey", alpha=0.4)]
ax.legend(handles, PRESENT + ["mAP@0.5:0.95", "mAP@0.5"],
          ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.15), fontsize=8)
save(fig, "fig1_accuracy_bars")

# ---------- Fig 2: training curves ----------
panels = [(MAP, "Validation mAP@0.5:0.95"), (MAP50, "Validation mAP@0.5"),
          ("train/box_loss", "Train box loss"), ("val/box_loss", "Validation box loss")]
fig, axes = plt.subplots(2, 2, figsize=(8, 5.6))
order = list(res["model"])
for ax, (col, title) in zip(axes.ravel(), panels):
    for k, name in enumerate(order):
        df = curves[name]
        if col not in df.columns:
            continue
        ax.plot(df["epoch"], df[col], color=LINE_COLORS[k % len(LINE_COLORS)],
                linestyle="-" if SIZE_NAME.get(name[-1]) == "Nano" else "--",
                linewidth=1.4, label=pretty(name))
    ax.set_title(title)
    ax.set_xlabel("Epoch")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, ncol=4, loc="lower center",
           bbox_to_anchor=(0.5, -0.07), fontsize=8)
fig.tight_layout()
save(fig, "fig2_training_curves")

# ---------- Fig 3: precision vs recall ----------
fig, ax = plt.subplots(figsize=(5, 4))
for k, (_, r) in enumerate(res.iterrows()):
    ax.scatter(r["recall"], r["precision"], s=45,
               color=SIZE_COLOR.get(r["size"], "#999999"),
               marker=MARKERS.get(r["size"], "o"))
    ax.annotate(r["label"], (r["recall"], r["precision"]),
                textcoords="offset points", xytext=(4, 4 if k % 2 == 0 else -10), fontsize=7)
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision vs. recall at best epoch")
handles = [plt.Line2D([], [], marker=MARKERS[s], color=SIZE_COLOR[s], linestyle="", label=s) for s in PRESENT]
ax.legend(handles=handles, fontsize=8)
save(fig, "fig3_precision_recall")

# ---------- Fig 4: accuracy vs efficiency ----------
if has_eff and res["params_M"].notna().any():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, col, xl in zip(axes, ["params_M", "GFLOPs", "latency_ms"],
                           ["Parameters (M, fused)", "GFLOPs (fused)", "Inference time (ms / image)"]):
        for k, (_, r) in enumerate(res.iterrows()):
            if pd.isna(r[col]):
                continue
            ax.scatter(r[col], r["mAP50-95"], s=45,
                       color=SIZE_COLOR.get(r["size"], "#999999"),
                       marker=MARKERS.get(r["size"], "o"))
            ax.annotate(r["label"], (r[col], r["mAP50-95"]),
                        textcoords="offset points", xytext=(4, 4 if k % 2 == 0 else -10), fontsize=7)
        ok = res[col].notna()
        fr = pareto(res.loc[ok, col], res.loc[ok, "mAP50-95"])
        if len(fr) > 1:
            ax.step([p[0] for p in fr], [p[1] for p in fr], where="post",
                    color="grey", linestyle="--", linewidth=1)
        ax.set_xlabel(xl)
        ax.set_ylabel("mAP@0.5:0.95")
    handles = [plt.Line2D([], [], marker=MARKERS[s], color=SIZE_COLOR[s], linestyle="", label=s) for s in PRESENT]
    axes[0].legend(handles=handles, fontsize=8)
    fig.tight_layout()
    save(fig, "fig4_accuracy_vs_efficiency")

# ---------- Fig 5: nano vs small within each YOLO version ----------
pairs = []
for base, g in res.groupby("base"):
    if {"Nano", "Small"} <= set(g["size"]):
        n = g[g["size"] == "Nano"].iloc[0]
        s = g[g["size"] == "Small"].iloc[0]
        pairs.append((pretty(base + "x")[:-1], n["mAP50-95"], s["mAP50-95"]))
if pairs:
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    w = 0.36
    for i, (lab, n, s) in enumerate(pairs):
        ax.bar(i - w / 2, n, w, color=SIZE_COLOR["Nano"], label="Nano" if i == 0 else None)
        ax.bar(i + w / 2, s, w, color=SIZE_COLOR["Small"], label="Small" if i == 0 else None)
        ax.text(i - w / 2, n + 0.003, f"{n:.3f}", ha="center", fontsize=7)
        ax.text(i + w / 2, s + 0.003, f"{s:.3f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(pairs)))
    ax.set_xticklabels([p[0] for p in pairs])
    ax.set_ylabel("mAP@0.5:0.95")
    ax.set_ylim(0, max(max(p[1], p[2]) for p in pairs) + 0.06)
    ax.legend()
    ax.set_title("Effect of model size")
    save(fig, "fig5_size_effect")

# ---------- results table (CSV + LaTeX) ----------
cols = ["label", "size", "precision", "recall", "mAP50", "mAP50-95"]
if has_eff:
    cols += ["params_M", "GFLOPs", "latency_ms"]
table = res[cols].copy()
table.to_csv(OUT / "analysis_table.csv", index=False)

header = {"label": "Model", "size": "Size", "precision": "P", "recall": "R",
          "mAP50": "mAP50", "mAP50-95": "mAP50-95", "params_M": "Params (M)",
          "GFLOPs": "GFLOPs", "latency_ms": "Inference (ms)"}
lines = ["\\begin{tabular}{" + "l" * 2 + "r" * (len(cols) - 2) + "}", "\\hline",
         " & ".join(header[c] for c in cols) + " \\\\", "\\hline"]
for _, r in table.iterrows():
    cells = [str(r[c]) if c in ("label", "size") else
             ("-" if pd.isna(r[c]) else f"{r[c]:.3f}") for c in cols]
    lines.append(" & ".join(cells) + " \\\\")
lines += ["\\hline", "\\end{tabular}"]
(OUT / "analysis_table.tex").write_text("\n".join(lines), encoding="utf-8")
print("saved analysis_table.csv / .tex")
print("Done. Figures are in", OUT)
