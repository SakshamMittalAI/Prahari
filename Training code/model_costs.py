"""
Recomputes cost numbers for every trained model straight from its best.pt, so you
don't need the old terminal output. Writes model_costs.csv.

Run (plugged in, nothing else open):   py -3.12 model_costs.py
"""
import csv
from pathlib import Path

from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops

# ---------------- EDIT THESE ----------------
RUNS = Path("C:/Users/daksh/CVIPPROJECT/runs_compare")
DATA = "C:/Users/daksh/CVIPPROJECT/human_yolo_15k_clean/human_yolo_15k/dataset.yaml"
IMGSZ = 640
BATCH = 32       # validation batch used for the speed measurement
REPEATS = 2      # runs per model; the run with the lowest inference time is kept
# --------------------------------------------

if __name__ == "__main__":
    rows = []
    for d in sorted(RUNS.iterdir()):
        w = d / "weights" / "best.pt"
        if not w.exists():
            continue
        print(f"\n##### {d.name}")

        # parameters and GFLOPs, unfused then fused
        m = YOLO(str(w))
        params = sum(x.numel() for x in m.model.parameters())
        gflops = get_flops(m.model, IMGSZ)
        m.model.fuse(verbose=False)
        f_params = sum(x.numel() for x in m.model.parameters())
        f_gflops = get_flops(m.model, IMGSZ)
        del m

        # speed (ms per image) and accuracy, from the validation routine
        best = None
        for _ in range(REPEATS):
            r = YOLO(str(w)).val(
                data=DATA, batch=BATCH, imgsz=IMGSZ, half=True, plots=False,
                workers=2, verbose=False, project=str(RUNS.parent / "val_runs"),
                name=d.name, exist_ok=True,
            )
            if best is None or r.speed["inference"] < best["inference"]:
                best = dict(r.speed)
                best["map50"], best["map"] = float(r.box.map50), float(r.box.map)

        rows.append({
            "model": d.name,
            "params_M_unfused": round(params / 1e6, 3),
            "GFLOPs_unfused": round(gflops, 2),
            "params_M_fused": round(f_params / 1e6, 3),
            "GFLOPs_fused": round(f_gflops, 2),
            "preprocess_ms": round(best["preprocess"], 2),
            "inference_ms": round(best["inference"], 2),
            "postprocess_ms": round(best["postprocess"], 2),
            "total_ms": round(best["preprocess"] + best["inference"] + best["postprocess"], 2),
            "mAP50": round(best["map50"], 4), "mAP50-95": round(best["map"], 4),
        })

    out = Path("model_costs.csv")
    with open(out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)
    print("\n=== model_costs.csv ===")
    print(out.read_text())