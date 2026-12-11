"""
Local web UI: upload an image -> every trained YOLO model runs on it -> side-by-side
detections plus a comparison table and charts.

Install once:   py -3.12 -m pip install gradio
Run:            py -3.12 app.py        (opens in your browser; runs on your own GPU)
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------- EDIT THESE ----------------
RUNS = Path("C:/Users/daksh/CVIPPROJECT/runs_compare")
TABLE = Path("C:/Users/daksh/CVIPPROJECT/paper_figures/analysis_table.csv")  # optional
# --------------------------------------------

MODELS = {}      # name -> YOLO model, filled by load_models()
EXTRA = {}       # pretty name -> (val mAP50-95, params in M), from analysis_table.csv
DEVICE = "cpu"
HALF = False


def pretty(name):
    if name.startswith("yolov"):
        return name.replace("yolov", "YOLOv", 1)
    return name.replace("yolo", "YOLO", 1)


# ---------------------------------------------------------------- helpers
def iou_matrix(a, b):
    """IoU between every box in a (N,4) and b (M,4), boxes as x1,y1,x2,y2."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def consensus_pct(all_boxes, name, thr=0.5):
    """% of this model's boxes that at least half of the OTHER models also found."""
    mine = all_boxes[name]
    others = [v for k, v in all_boxes.items() if k != name]
    if len(mine) == 0 or not others:
        return np.nan
    votes = np.zeros(len(mine))
    for o in others:
        if len(o):
            votes += (iou_matrix(mine, o).max(axis=1) >= thr)
    return 100.0 * float((votes >= len(others) / 2).mean())


def make_plot(df):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    specs = [("People detected", "People detected"),
             ("Avg confidence", "Average confidence"),
             ("Inference (ms)", "Inference time (ms)")]
    for ax, (col, title) in zip(axes, specs):
        vals = pd.to_numeric(df[col], errors="coerce")
        ax.barh(df["Model"], vals, color="#0072B2")
        ax.invert_yaxis()
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", alpha=0.3)
        for i, v in enumerate(vals):
            if pd.notna(v):
                ax.text(v, i, f" {v:.2f}" if col == "Avg confidence" else f" {v:.1f}",
                        va="center", fontsize=8)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- main logic
def run(image, conf, iou, imgsz):
    import gradio as gr

    if image is None:
        raise gr.Error("Upload an image first.")
    gallery, rows, boxes = [], [], {}
    for name, model in MODELS.items():
        r = model.predict(image, conf=conf, iou=iou, imgsz=int(imgsz),
                          device=DEVICE, half=HALF, verbose=False)[0]
        xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        boxes[name] = xyxy
        ms = float(r.speed["inference"])
        annotated = r.plot()[..., ::-1]  # BGR -> RGB
        label = pretty(name)
        gallery.append((annotated, f"{label}: {len(xyxy)} people, {ms:.1f} ms"))
        extra = EXTRA.get(label, (np.nan, np.nan))
        rows.append({
            "Model": label,
            "People detected": len(xyxy),
            "Avg confidence": float(confs.mean()) if len(confs) else np.nan,
            "Min confidence": float(confs.min()) if len(confs) else np.nan,
            "Inference (ms)": round(ms, 1),
            "Agreement with others (%)": None,
            "Val mAP50-95": extra[0],
            "Params (M)": extra[1],
        })
    for row, name in zip(rows, MODELS):
        row["Agreement with others (%)"] = consensus_pct(boxes, name)

    df = pd.DataFrame(rows)
    shown = df.copy()
    for c in ["Avg confidence", "Min confidence", "Val mAP50-95"]:
        shown[c] = shown[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
    shown["Agreement with others (%)"] = shown["Agreement with others (%)"].map(
        lambda v: "" if pd.isna(v) else f"{v:.0f}")
    shown["Params (M)"] = shown["Params (M)"].map(lambda v: "" if pd.isna(v) else f"{v:.2f}")

    counts = df["People detected"]
    med = int(np.median(counts))
    odd = df.loc[counts != med, "Model"].tolist()
    summary = f"**Median count: {med} people.** " + (
        "Models that differ: " + ", ".join(
            f"{m} ({c})" for m, c in zip(odd, counts[counts != med])) + "."
        if odd else "All models agree on the count.")
    return gallery, shown, make_plot(df), summary


def load_models():
    global DEVICE, HALF
    import torch
    from ultralytics import YOLO

    DEVICE = 0 if torch.cuda.is_available() else "cpu"
    HALF = DEVICE != "cpu"
    print("Device:", torch.cuda.get_device_name(0) if HALF else "CPU (slow)")
    for d in sorted(RUNS.iterdir()):
        w = d / "weights" / "best.pt"
        if w.exists():
            print("Loading", d.name)
            m = YOLO(str(w))
            m.predict(np.zeros((640, 640, 3), dtype=np.uint8), device=DEVICE,
                      half=HALF, verbose=False)  # warm-up so timings are fair
            MODELS[d.name] = m
    if not MODELS:
        raise SystemExit(f"No best.pt files found under {RUNS}")
    if TABLE.exists():
        t = pd.read_csv(TABLE)
        for _, r in t.iterrows():
            EXTRA[r["label"]] = (r.get("mAP50-95", np.nan), r.get("params_M", np.nan))


def build_ui():
    import gradio as gr

    with gr.Blocks(title="YOLO model comparison") as demo:
        gr.Markdown("# YOLO model comparison\n"
                    "Upload an image. Every trained model runs on it, and you can compare "
                    "detections, confidence and speed side by side.")
        with gr.Row():
            with gr.Column(scale=1):
                img = gr.Image(type="pil", label="Input image")
                conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="Confidence threshold")
                iou = gr.Slider(0.3, 0.9, value=0.7, step=0.05, label="NMS IoU threshold")
                imgsz = gr.Dropdown([320, 480, 640, 800, 960], value=640, label="Image size")
                btn = gr.Button("Run all models", variant="primary")
            with gr.Column(scale=3):
                summary = gr.Markdown()
                gallery = gr.Gallery(label="Detections per model", columns=3,
                                     height="auto", object_fit="contain")
        table = gr.Dataframe(label="Comparison", interactive=False)
        plot = gr.Plot(label="Charts")
        gr.Markdown("*Agreement = share of a model's boxes that at least half of the other "
                    "models also found (IoU >= 0.5). It needs no ground truth, but it only "
                    "measures consensus, not correctness. Val mAP and params come from "
                    "training and need paper_figures/analysis_table.csv.*")
        btn.click(run, [img, conf, iou, imgsz], [gallery, table, plot, summary])
    return demo


if __name__ == "__main__":
    load_models()
    build_ui().launch(inbrowser=True)