#!/usr/bin/env python3
"""
clean_yolo_human_dataset.py
===========================
Fast (~2-3 minute) post-cleaning script for an already-built `human_yolo_15k.zip`
saved in Google Drive. Fixes the two data-quality issues without re-downloading
your 15,000 images:

1. Removes MS COCO `iscrowd=1` crowd-region boxes from COCO label files (re-syncing
   only `iscrowd=0` individual person boxes from the official COCO-2017 JSONs).
   If a COCO image only had crowd boxes and zero individual boxes, it is removed.
2. Audits every hard-negative background image (empty `.txt` label) using a
   pretrained `yolo11x.pt` detector (`classes=[0]`, `conf=0.35`). Any negative image
   that actually contains an unlabeled person (e.g., from Open Images subclasses or
   unannotated background people) is automatically removed.
3. Recomputes `dataset_statistics_clean.json` (with a full cleaning audit for your
   research paper) and saves `human_yolo_15k_clean.zip` back to Google Drive without
   overwriting your original `human_yolo_15k.zip`.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("DatasetCleaner")


def xywh_abs_to_yolo_line(
    x_min: float,
    y_min: float,
    box_w: float,
    box_h: float,
    img_w: int,
    img_h: int,
    min_norm_size: float = 0.002,
) -> Optional[str]:
    if img_w <= 0 or img_h <= 0 or box_w <= 0 or box_h <= 0:
        return None
    x1 = max(0.0, min(float(img_w), x_min))
    y1 = max(0.0, min(float(img_h), y_min))
    x2 = max(0.0, min(float(img_w), x_min + box_w))
    y2 = max(0.0, min(float(img_h), y_min + box_h))
    cw, ch = x2 - x1, y2 - y1
    if cw <= 1.0 or ch <= 1.0:
        return None
    xc = ((x1 + x2) / 2.0) / float(img_w)
    yc = ((y1 + y2) / 2.0) / float(img_h)
    nw = cw / float(img_w)
    nh = ch / float(img_h)
    if nw < min_norm_size or nh < min_norm_size:
        return None
    return f"0 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}"


def locate_dataset_root(extract_dir: Path) -> Path:
    """Finds the folder containing `train/` and `val/` after unzipping."""
    if (extract_dir / "train").is_dir() and (extract_dir / "val").is_dir():
        return extract_dir
    nested = extract_dir / "human_yolo_15k"
    if (nested / "train").is_dir() and (nested / "val").is_dir():
        return nested
    raise FileNotFoundError(f"Could not find train/ and val/ inside {extract_dir}")


def strip_coco_iscrowd_boxes(dataset_root: Path, temp_dir: Path) -> Dict[str, int]:
    """
    Downloads only the COCO-2017 annotation JSONs (~241 MB) and removes any `iscrowd=1`
    person boxes from COCO images in `train/` and `val/`.
    """
    temp_dir.mkdir(parents=True, exist_ok=True)
    ann_zip = temp_dir / "annotations_trainval2017.zip"
    if not ann_zip.is_file():
        logger.info("Downloading COCO-2017 annotations JSONs (~241 MB)...")
        urllib.request.urlretrieve(
            "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
            str(ann_zip),
        )
    with zipfile.ZipFile(ann_zip, "r") as zf:
        zf.extractall(temp_dir)

    non_crowd_boxes: Dict[str, List[Tuple[float, float, float, float]]] = defaultdict(list)
    crowd_box_counts: Counter = Counter()

    for jname in ["instances_train2017.json", "instances_val2017.json"]:
        jpath = temp_dir / "annotations" / jname
        if not jpath.is_file():
            continue
        logger.info(f"Scanning {jname} for iscrowd=1 person boxes...")
        data = json.loads(jpath.read_text(encoding="utf-8"))
        id_to_stem = {img["id"]: Path(img["file_name"]).stem for img in data.get("images", [])}
        for ann in data.get("annotations", []):
            if ann.get("category_id") != 1:
                continue
            st = id_to_stem.get(ann["image_id"])
            if not st:
                continue
            if ann.get("iscrowd", 0) == 1:
                crowd_box_counts[st] += 1
            else:
                non_crowd_boxes[st].append(tuple(ann["bbox"]))

    coco_id_pattern = re.compile(r"(\d{12})")
    images_cleaned = 0
    crowd_boxes_removed = 0
    crowd_only_images_dropped = 0

    for split in ["train", "val"]:
        img_dir = dataset_root / split / "images"
        lbl_dir = dataset_root / split / "labels"
        if not img_dir.is_dir():
            img_dir = dataset_root / split
            lbl_dir = dataset_root / split

        for img_path in sorted(img_dir.glob("*.*")):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            stem_low = img_path.stem.lower()
            if "coco" not in stem_low or stem_low.startswith("neg_"):
                continue

            match = coco_id_pattern.search(img_path.stem)
            if not match:
                continue
            coco_stem = match.group(1)

            if crowd_box_counts.get(coco_stem, 0) == 0:
                continue

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            with Image.open(img_path) as im:
                w, h = im.size

            clean_lines = [
                line
                for (x, y, bw, bh) in non_crowd_boxes.get(coco_stem, [])
                if (line := xywh_abs_to_yolo_line(x, y, bw, bh, w, h)) is not None
            ]

            crowd_boxes_removed += crowd_box_counts[coco_stem]
            if clean_lines:
                lbl_path.write_text("\n".join(clean_lines) + "\n", encoding="utf-8")
                images_cleaned += 1
            else:
                # Image only contained a crowd box and no individual boxes -> drop cleanly
                img_path.unlink(missing_ok=True)
                lbl_path.unlink(missing_ok=True)
                crowd_only_images_dropped += 1

    shutil.rmtree(temp_dir, ignore_errors=True)
    logger.info(
        f"[COCO iscrowd cleanup] Removed {crowd_boxes_removed} iscrowd=1 boxes across "
        f"{images_cleaned} images (dropped {crowd_only_images_dropped} crowd-only images)."
    )
    return {
        "coco_iscrowd_boxes_removed": crowd_boxes_removed,
        "coco_images_rewritten": images_cleaned,
        "coco_crowd_only_images_dropped": crowd_only_images_dropped,
    }


def audit_hard_negatives_with_yolo(
    dataset_root: Path,
    weights: str = "yolo11x.pt",
    conf_thres: float = 0.35,
    batch_size: int = 32,
) -> Dict[str, int]:
    """
    Runs a strong pretrained Ultralytics detector (`yolo11x.pt`) over every empty-label
    hard-negative image and removes any image where a human is detected.
    """
    from ultralytics import YOLO

    neg_pairs: List[Tuple[Path, Path]] = []
    for split in ["train", "val"]:
        img_dir = dataset_root / split / "images"
        lbl_dir = dataset_root / split / "labels"
        if not img_dir.is_dir():
            img_dir = dataset_root / split
            lbl_dir = dataset_root / split

        for img_path in sorted(img_dir.glob("*.*")):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.is_file() or lbl_path.read_text(encoding="utf-8").strip() == "":
                neg_pairs.append((img_path, lbl_path))

    logger.info(
        f"[Hard-Negative Audit] Auditing {len(neg_pairs)} background images using {weights} "
        f"(conf >= {conf_thres})..."
    )
    model = YOLO(weights)
    contaminated_removed = 0

    for i in range(0, len(neg_pairs), batch_size):
        chunk = neg_pairs[i : i + batch_size]
        paths = [str(p[0]) for p in chunk]
        preds = model.predict(source=paths, classes=[0], conf=conf_thres, verbose=False)
        for (img_path, lbl_path), pred in zip(chunk, preds):
            if pred.boxes is not None and len(pred.boxes) > 0:
                img_path.unlink(missing_ok=True)
                lbl_path.unlink(missing_ok=True)
                contaminated_removed += 1

    clean_kept = len(neg_pairs) - contaminated_removed
    logger.info(
        f"[Hard-Negative Audit] Removed {contaminated_removed} contaminated negatives containing "
        f"unlabeled people; kept {clean_kept} verified clean background images."
    )
    return {
        "hard_negatives_audited": len(neg_pairs),
        "contaminated_negatives_removed": contaminated_removed,
        "clean_negatives_kept": clean_kept,
        "audit_model": weights,
        "audit_conf_threshold": conf_thres,
    }


def recompute_statistics(dataset_root: Path, cleaning_audit: dict) -> dict:
    """Recomputes exact split statistics for the research paper after cleaning."""
    stats: dict = {"cleaning_audit": cleaning_audit}
    for split in ["train", "val"]:
        img_dir = dataset_root / split / "images"
        lbl_dir = dataset_root / split / "labels"
        if not img_dir.is_dir():
            img_dir = dataset_root / split
            lbl_dir = dataset_root / split

        total_imgs = 0
        neg_imgs = 0
        total_boxes = 0
        source_counts = Counter()

        for img_path in sorted(img_dir.glob("*.*")):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            total_imgs += 1
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            lines = (
                [ln for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if lbl_path.is_file()
                else []
            )
            n_boxes = len(lines)
            total_boxes += n_boxes
            if n_boxes == 0:
                neg_imgs += 1

            s_low = img_path.stem.lower()
            if "coco" in s_low:
                src = "coco-2017_negative" if n_boxes == 0 else "coco-2017"
            elif "openimg" in s_low:
                src = "open-images-v7_negative" if n_boxes == 0 else "open-images-v7"
            elif "kitti" in s_low:
                src = "kitti_negative" if n_boxes == 0 else "kitti"
            else:
                src = "pascal-voc_negative" if n_boxes == 0 else "pascal-voc"
            source_counts[src] += 1

        stats[split] = {
            "total_images": total_imgs,
            "positive_human_images": total_imgs - neg_imgs,
            "background_negative_images": neg_imgs,
            "total_human_bounding_boxes": total_boxes,
            "mean_humans_per_image": round(total_boxes / max(1, total_imgs), 2),
            "source_breakdown": dict(source_counts),
        }

    stats_path = dataset_root / "dataset_statistics_clean.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean an already-built human_yolo_15k.zip in Google Drive."
    )
    parser.add_argument(
        "--drive-zip",
        type=Path,
        default=Path("/content/drive/MyDrive/YOLO_Human_Dataset_15K/human_yolo_15k.zip"),
        help="Path to your existing human_yolo_15k.zip in Google Drive.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("/content/human_yolo_15k_clean_work"),
        help="Temporary local Colab directory for fast cleaning.",
    )
    parser.add_argument(
        "--out-drive-dir",
        type=Path,
        default=Path("/content/drive/MyDrive/YOLO_Human_Dataset_15K"),
        help="Google Drive folder where `human_yolo_15k_clean.zip` will be saved.",
    )
    parser.add_argument(
        "--audit-weights",
        type=str,
        default="yolo11x.pt",
        help="Pretrained YOLO model used to audit hard-negative images (default: yolo11x.pt).",
    )
    parser.add_argument(
        "--audit-conf",
        type=float,
        default=0.35,
        help="Confidence threshold for flagging unlabeled people in hard negatives (default: 0.35).",
    )
    args = parser.parse_args()

    if not args.drive_zip.is_file():
        raise FileNotFoundError(f"Zip not found: {args.drive_zip}")

    if args.work_dir.exists():
        shutil.rmtree(args.work_dir)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Unzipping {args.drive_zip} to {args.work_dir} ...")
    with zipfile.ZipFile(args.drive_zip, "r") as zf:
        zf.extractall(args.work_dir)

    dataset_root = locate_dataset_root(args.work_dir)

    # 1. Strip COCO iscrowd=1 crowd boxes
    coco_audit = strip_coco_iscrowd_boxes(dataset_root, args.work_dir / "_coco_ann_tmp")

    # 2. Audit all hard negatives with yolo11x.pt to remove unlabeled humans
    neg_audit = audit_hard_negatives_with_yolo(
        dataset_root, weights=args.audit_weights, conf_thres=args.audit_conf
    )

    # 3. Recompute clean statistics for your paper
    stats = recompute_statistics(dataset_root, {**coco_audit, **neg_audit})

    # 4. Save clean archive to Google Drive (original zip remains untouched as backup)
    args.out_drive_dir.mkdir(parents=True, exist_ok=True)
    clean_zip = args.out_drive_dir / "human_yolo_15k_clean.zip"
    logger.info(f"Saving cleaned dataset archive to {clean_zip} ...")
    with zipfile.ZipFile(clean_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for fpath in sorted(dataset_root.rglob("*")):
            if fpath.is_file():
                arcname = Path("human_yolo_15k") / fpath.relative_to(dataset_root)
                zf.write(fpath, arcname)

    shutil.copy2(
        dataset_root / "dataset_statistics_clean.json",
        args.out_drive_dir / "dataset_statistics_clean.json",
    )
    logger.info("Cleaning complete! Updated statistics:\n" + json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()