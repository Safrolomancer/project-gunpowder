# Find vehicles, people and aircraft in new photos, save results with boxes
import argparse
import sys
from importlib import import_module
from pathlib import Path

import torch
from PIL import Image
from torchvision.ops import box_iou
from ultralytics import YOLO

from settings import LABELING_MODEL, NEW_MODEL, RESULTS, START_MODEL, TEST_PHOTOS, list_photos

LABELS = {0: "Military vehicle", 1: "Person", 2: "Aircraft"}
BASE_CLASSES = {0: 1, 4: 2}  # base YOLO: 0 = person, 4 = airplane

parser = argparse.ArgumentParser(description="Find military vehicles, people and aircraft in photos")
parser.add_argument("--photos", type=Path, default=TEST_PHOTOS, help="folder with photos")
parser.add_argument("--model", type=Path, default=NEW_MODEL)
parser.add_argument("--confidence", type=float, default=0.25, help="minimum confidence, from 0 to 1")
parser.add_argument("--accurate", action="store_true",
                    help="find vehicles with Grounding DINO: slower, but misses fewer (uses its own confidence)")
args = parser.parse_args()

if args.accurate and not (LABELING_MODEL / "hub").exists():
    sys.exit(f"Grounding DINO not found in {LABELING_MODEL}")

out = RESULTS / (args.photos.resolve().name + ("_accurate" if args.accurate else ""))
out.mkdir(parents=True, exist_ok=True)
model = YOLO(args.model)
base_model = YOLO(START_MODEL)
if args.accurate:
    labeler = import_module("1_make_auto_labels")
    detect = labeler.load_labeler()
for photo in list_photos(args.photos):
    result = model.predict(photo, conf=args.confidence, verbose=False)[0]
    vehicles = result.boxes.data.cpu().clone()
    if args.accurate:
        found = labeler.choose_boxes(detect(Image.open(photo).convert("RGB")))
        vehicles = torch.zeros((len(found), 6))
        vehicles[:, :5] = torch.from_numpy(found)
    base_result = base_model.predict(photo, conf=args.confidence, classes=list(BASE_CLASSES), verbose=False)[0]
    others = base_result.boxes.data.cpu().clone()
    for box in others:
        box[5] = BASE_CLASSES[int(box[5])]
    if len(vehicles) and len(others):
        # a vehicle can look like an aircraft to the base model
        same = box_iou(others[:, :4], vehicles[:, :4]).max(dim=1).values > 0.5
        others = others[~(same & (others[:, 5] == 2))]
    boxes = torch.cat([vehicles, others])

    result.names = LABELS
    result.update(boxes=boxes)
    result.save(str(out / f"{photo.stem}.jpg"))
    counts = ", ".join(f"{name} {int((boxes[:, 5] == i).sum())}" for i, name in LABELS.items())
    print(f"{photo.name}: {counts}")
print(f"Photos with boxes: {out}")
