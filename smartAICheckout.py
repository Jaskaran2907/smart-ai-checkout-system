import subprocess, sys, os

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics"])

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
from datetime import datetime
from ultralytics import YOLO

CURRENCY = "₹"
TAX_RATE = 0.05
CONF_THRESHOLD = 0.35
IOU_THRESHOLD = 0.50
MULTI_IMAGE_MODE = "separate"
CUSTOM_WEIGHTS = None

PRICE_CATALOG = {
    "banana": 25, "apple": 40, "orange": 35, "broccoli": 80,
    "carrot": 20, "hot dog": 100, "pizza": 250, "donut": 50,
    "cake": 300, "sandwich": 120, "bottle": 30, "cup": 40,
    "bowl": 60, "wine glass": 100, "knife": 80, "fork": 25,
    "spoon": 25, "book": 200, "cell phone": 15000
}

model = YOLO(CUSTOM_WEIGHTS if CUSTOM_WEIGHTS else "yolov8m.pt")
name_to_id = {n.lower(): i for i, n in model.names.items()}
valid_ids = [name_to_id[k] for k in PRICE_CATALOG if k in name_to_id]
missing = [k for k in PRICE_CATALOG if k not in name_to_id]

if missing:
    print("Products not supported by model:", missing)

image_paths = []

try:
    from google.colab import files
    print("Upload one or more product images...")
    uploaded = files.upload()
    image_paths = list(uploaded.keys())
except Exception:
    pass

if not image_paths:
    print("No upload found. Downloading demo image...")
    import urllib.request
    urllib.request.urlretrieve("https://ultralytics.com/images/bus.jpg", "demo.jpg")
    image_paths = ["demo.jpg"]

per_image_counts = []
annotated = []

for path in image_paths:
    res = model.predict(
        path,
        conf=CONF_THRESHOLD,
        iou=IOU_THRESHOLD,
        classes=valid_ids,
        verbose=False
    )[0]

    names = [model.names[int(c)].lower() for c in res.boxes.cls]
    per_image_counts.append(Counter(names))
    annotated.append((path, cv2.cvtColor(res.plot(), cv2.COLOR_BGR2RGB), len(names)))

if MULTI_IMAGE_MODE == "single_cart":
    total_counts = Counter()
    for c in per_image_counts:
        for k, v in c.items():
            total_counts[k] = max(total_counts[k], v)
else:
    total_counts = Counter()
    for c in per_image_counts:
        total_counts.update(c)

n = len(annotated)
cols = min(n, 2)
rows = (n + cols - 1) // cols

fig, axes = plt.subplots(rows, cols, figsize=(8 * cols, 6 * rows))
axes = np.array(axes).reshape(-1)

for ax in axes:
    ax.axis("off")

for ax, (p, img, k) in zip(axes, annotated):
    ax.imshow(img)
    ax.set_title(f"{os.path.basename(p)} ({k} items detected)")

plt.tight_layout()
plt.show()

rows_ = []

for item, qty in sorted(total_counts.items()):
    unit = PRICE_CATALOG[item]
    rows_.append({
        "Item": item.title(),
        "Qty": qty,
        "Unit Price": unit,
        "Amount": round(unit * qty, 2)
    })

print("\n" + "=" * 50)
print("          AI SMART CHECKOUT RECEIPT")
print("   ", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
print("=" * 50)

if not rows_:
    print("No billable products detected.")
else:
    df = pd.DataFrame(rows_)
    subtotal = df["Amount"].sum()
    tax = round(subtotal * TAX_RATE, 2)
    total = round(subtotal + tax, 2)

    print(f"{'Item':<16}{'Qty':>5}{'Unit':>10}{'Amount':>12}")
    print("-" * 50)

    for r in rows_:
        print(
            f"{r['Item']:<16}{r['Qty']:>5}"
            f"{CURRENCY + format(r['Unit Price'], '.2f'):>10}"
            f"{CURRENCY + format(r['Amount'], '.2f'):>12}"
        )

    print("-" * 50)
    print(f"{'Subtotal':<31}{CURRENCY + format(subtotal, '.2f'):>19}")
    print(f"{'Tax (' + str(int(TAX_RATE * 100)) + '%)':<31}{CURRENCY + format(tax, '.2f'):>19}")
    print("=" * 50)
    print(f"{'TOTAL':<31}{CURRENCY + format(total, '.2f'):>19}")
    print("=" * 50)

    df.to_csv("receipt.csv", index=False)
    print("Saved receipt.csv")