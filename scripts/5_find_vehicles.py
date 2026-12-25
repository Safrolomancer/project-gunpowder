# Find vehicles, people and aircraft in new photos, save results with boxes
import argparse
from pathlib import Path

import torch
from torchvision.ops import box_iou
from ultralytics import YOLO

from settings import NEW_MODEL, RESULTS, START_MODEL, TEST_PHOTOS, list_photos

LABELS = {0: "Military vehicle", 1: "Person", 2: "Aircraft"}
BASE_CLASSES = {0: 1, 4: 2}  # base YOLO: 0 = person, 4 = airplane

parser = argparse.ArgumentParser(description="Find military vehicles, people and aircraft in photos")
parser.add_argument("--photos", type=Path, default=TEST_PHOTOS, help="folder with photos")
parser.add_argument("--model", type=Path, default=NEW_MODEL)
parser.add_argument("--confidence", type=float, default=0.25, help="minimum confidence, from 0 to 1")
args = parser.parse_args()

out = RESULTS / args.photos.resolve().name
out.mkdir(parents=True, exist_ok=True)
model = YOLO(args.model)
base_model = YOLO(START_MODEL)
for photo in list_photos(args.photos):
    result = model.predict(photo, conf=args.confidence, verbose=False)[0]
    vehicles = result.boxes.data.cpu().clone()
    others = base_model.predict(photo, conf=args.confidence, classes=list(BASE_CLASSES), verbose=False)[0].boxes.data.cpu().clone()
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
