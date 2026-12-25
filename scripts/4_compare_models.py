# Compare models on the test photos
import argparse
import json
import tempfile
from pathlib import Path

from ultralytics import YOLO

from settings import (CLASS_NAME, MANUAL_LABELS, NEW_MODEL, OLD_MODEL, RESULTS, TRAINING_SET,
                      list_photos, read_boxes)

parser = argparse.ArgumentParser(description="Compare models")
parser.add_argument("models", nargs="*", type=Path, default=[OLD_MODEL, NEW_MODEL])
parser.add_argument("--split", choices=["test", "val"], default="test")
args = parser.parse_args()

photos = list_photos(TRAINING_SET / "images" / args.split)
manual = [p for p in photos if any(
    r[0] in (0, 2) for r in read_boxes(MANUAL_LABELS / "obj_train_data" / f"{p.stem}.txt"))]
groups = {"all photos": photos, "manual labels": manual, "auto labels": [p for p in photos if p not in manual]}

rows = ["model,photos,count,precision,recall,mAP50,mAP50-95"]
with tempfile.TemporaryDirectory() as tmp:
    for model_path in args.models:
        for group, items in groups.items():
            if not items:
                continue
            listing = Path(tmp) / "photos.txt"
            listing.write_text("\n".join(map(str, items)) + "\n")
            data = Path(tmp) / "data.yaml"
            data.write_text(f"train: {json.dumps(str(listing))}\nval: {json.dumps(str(listing))}\n"
                            f"names:\n  0: {json.dumps(CLASS_NAME)}\n")
            box = YOLO(model_path).val(data=str(data), device="cpu", workers=0, plots=False, verbose=False,
                                       project=tmp, name="val", exist_ok=True).box
            rows.append(f"{model_path.stem},{group},{len(items)},{box.mp:.3f},{box.mr:.3f},{box.map50:.3f},{box.map:.3f}")

print("\n" + "\n".join(rows))
if args.split == "test":
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "model_comparison.csv").write_text("\n".join(rows) + "\n")
