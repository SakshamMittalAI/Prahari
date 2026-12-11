from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

DS = Path("C:/Users/daksh/CVIPPROJECT/human_yolo_15k_clean/human_yolo_15k")
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for split in ["train", "val"]:
    imgs = [p for p in (DS / split / "images").iterdir() if p.suffix.lower() in EXT]
    sizes, boxes, empty = [], [], 0
    for p in imgs:
        with Image.open(p) as im:
            sizes.append(im.size)  # (width, height)
        lab = DS / split / "labels" / (p.stem + ".txt")
        rows = [l.split() for l in lab.read_text().splitlines() if l.strip()] if lab.exists() else []
        if not rows:
            empty += 1
        boxes += [(float(r[3]), float(r[4])) for r in rows]  # normalised w, h

    w = np.array([s[0] for s in sizes]); h = np.array([s[1] for s in sizes])
    area = np.array([bw * bh for bw, bh in boxes]) if boxes else np.array([])
    print(f"\n=== {split} ===")
    print("images:", len(imgs), "| without people (background):", empty)
    print("person boxes:", len(boxes), "| mean per image:", round(len(boxes) / max(len(imgs), 1), 2))
    print("width  min/median/max:", w.min(), int(np.median(w)), w.max())
    print("height min/median/max:", h.min(), int(np.median(h)), h.max())
    print("most common sizes:", Counter(sizes).most_common(3))
    if len(area):
        print("box size vs image area: <1%:", f"{(area < 0.01).mean():.0%}",
              "| 1-10%:", f"{((area >= 0.01) & (area < 0.10)).mean():.0%}",
              "| >10%:", f"{(area >= 0.10).mean():.0%}")