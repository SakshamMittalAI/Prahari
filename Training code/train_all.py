import csv
import gc
import sys
from pathlib import Path

import torch
from ultralytics import YOLO

# ---------------- EDIT THESE ----------------
DATA = "C:/Users/daksh/CVIPPROJECT/human_yolo_15k_clean/human_yolo_15k/dataset.yaml"
PROJECT = "C:/Users/daksh/CVIPPROJECT/runs_compare"
EPOCHS = 25          # keep the SAME in both sessions
IMGSZ = 640
WORKERS = 2

SESSION = 3         # change to 2 for your 2-hour session

MODELS_BY_SESSION = {
    1: {  # about 4-5 hours
        "yolov8n.pt": 16, "yolov9t.pt": 16, "yolov10n.pt": 16,
        "yolo11n.pt": 16, "yolo12n.pt": 16,
    },
        2: {  # your 2-hour block: one small model, maybe a second if time allows
        "yolov9s.pt": 16, "yolov8s.pt": 16,
    },
    3: {  # later, whenever you have time
        "yolo11s.pt": 16, "yolov10s.pt": 16, "yolo12s.pt": 16,
    },
}
MODELS = MODELS_BY_SESSION[SESSION]
# --------------------------------------------


def read_results(name):
    f = Path(PROJECT) / name / "results.csv"
    if not f.exists():
        return None
    with open(f, newline="") as fh:
        rows = list(csv.DictReader(fh))
    rows = [{k.strip(): v.strip() for k, v in r.items()} for r in rows]
    return rows or None


def is_done(name):
    rows = read_results(name)
    return rows is not None and len(rows) >= EPOCHS


def check_setup():
    if not torch.cuda.is_available():
        sys.exit("GPU not found: torch.cuda.is_available() is False.")
    print("GPU:", torch.cuda.get_device_name(0))
    if not Path(DATA).exists():
        sys.exit(f"dataset.yaml not found: {DATA}")
    print("Dataset yaml found.")


def train_one(weights, batch):
    name = weights.replace(".pt", "")
    if is_done(name):
        print(f"[skip] {name} already finished")
        return
    while batch >= 1:
        try:
            print(f"\n=== Training {name} (batch={batch}) ===")
            YOLO(weights).train(
                data=DATA, epochs=EPOCHS, imgsz=IMGSZ, batch=batch,
                workers=WORKERS, amp=True, seed=0, patience=20,
                project=PROJECT, name=name, exist_ok=True,
            )
            return
        except torch.cuda.OutOfMemoryError:
            print(f"Out of memory at batch={batch}, halving.")
            batch //= 2
        except Exception as e:
            print(f"[error] {name}: {e}")
            return
        finally:
            torch.cuda.empty_cache()
            gc.collect()
    print(f"[fail] {name}: out of memory even at batch=1, skipping")


def compare():
    out = []
    for d in sorted(Path(PROJECT).iterdir()):
        if not d.is_dir():
            continue
        rows = read_results(d.name)
        if not rows:
            continue
        best = max(rows, key=lambda r: float(r.get("metrics/mAP50-95(B)", 0) or 0))
        out.append({
            "model": d.name,
            "epochs_run": len(rows),
            "precision": best.get("metrics/precision(B)"),
            "recall": best.get("metrics/recall(B)"),
            "mAP50": best.get("metrics/mAP50(B)"),
            "mAP50-95": best.get("metrics/mAP50-95(B)"),
        })
    if not out:
        print("No results to compare yet.")
        return
    out.sort(key=lambda r: float(r["mAP50-95"] or 0), reverse=True)
    with open("comparison.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=out[0].keys())
        w.writeheader()
        w.writerows(out)
    print("\n=== Comparison (best epoch per model) ===")
    for r in out:
        print(f"{r['model']:<12} epochs={r['epochs_run']:<3} "
              f"mAP50-95={r['mAP50-95']}  mAP50={r['mAP50']}")
    print("Saved comparison.csv")


if __name__ == "__main__":
    check_setup()
    Path(PROJECT).mkdir(parents=True, exist_ok=True)
    for weights, batch in MODELS.items():
        train_one(weights, batch)
    compare()