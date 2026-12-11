# Prahari

Human detection benchmark and comparison across YOLO architectures (`YOLOv8n`, `YOLOv8s`, `YOLOv9t`, `YOLOv10n`, `YOLO11n`, `YOLO11s`, `YOLO12n`), including dataset preparation, training scripts, cost/accuracy evaluation, paper figures, and a Gradio comparison UI.

## Repository Structure

- `Build_Yolo_Human_Dataset (1).ipynb` — Notebook for building the YOLO human detection dataset.
- `Training code/clean_yolo_human_dataset.py` — Dataset cleaning and validation script.
- `Training code/dataset_stats.py` — Split statistics (image dimensions, person box counts, area distribution).
- `Training code/train_all.py` — Trains and compares YOLO variants using Ultralytics.
- `Training code/model_costs.py` — Evaluates parameter counts, GFLOPs, inference speed, and mAP (`model_costs.csv`).
- `Training code/plot_paper_figures.py` — Generates publication plots and LaTeX/CSV summary tables in `Training code/paper_figures/`.
- `Training code/app.py` — Local Gradio web app for side-by-side multi-model inference comparison.
- `Training code/comparison.csv` & `Training code/model_costs.csv` — Aggregated benchmark results.
- `Training code/paper_figures/` — Generated accuracy, efficiency, and training curve figures.
- `Training code/runs_compare/` — Per-model training configs (`args.yaml`), epoch metrics (`results.csv`), and evaluation curves (model `.pt` checkpoints and batch images are excluded via `.gitignore`).
