# Split labeled photos into train / val / test
import json
import random
import shutil
import sys

import numpy as np
from PIL import Image

from settings import (AUTO_LABELS, CLASS_NAME, MANUAL_LABELS, PHOTOS, TRAINING_SET,
                      VEHICLE_CLASSES, list_photos, read_boxes)

# not in the old model's train set
OLD_MODEL_UNSEEN = ["Tank17", "Tank21", "Tank35", "Tank37", "Tank41", "Tank9"]
OLD_MODEL_SAW_AS_EMPTY = ["Tank59", "Tank8", "Tank60"]  # in its train set, Tank8 = Tank59
EXTRA_TEST = 8   # auto-labeled photos in test
VAL_PHOTOS = 6
SEED = 42


def fingerprint(path):
    a = np.asarray(Image.open(path).convert("L").resize((17, 16)), float)
    return a[:, 1:] > a[:, :-1]


names = [n.strip() for n in (MANUAL_LABELS / "obj.names").read_text().splitlines() if n.strip()]


def has_manual_vehicles(stem):
    rows = read_boxes(MANUAL_LABELS / "obj_train_data" / f"{stem}.txt")
    return any(names[r[0]] in VEHICLE_CLASSES for r in rows)


# skip duplicates, manual labels first
photos = sorted(list_photos(PHOTOS), key=lambda p: (not has_manual_vehicles(p.stem), p.name))
unique, prints = [], []
for photo in photos:
    f = fingerprint(photo)
    twin = next((u for u, g in zip(unique, prints) if (f != g).sum() < 12), None)
    if twin:
        print(f"Duplicate skipped: {photo.name} = {twin.name}")
        continue
    if not (AUTO_LABELS / "labels" / f"{photo.stem}.txt").exists():
        print(f"No reliable labels, skipped: {photo.name}")
        continue
    unique.append(photo)
    prints.append(f)

if not unique:
    sys.exit("No labels found. Run 1_make_auto_labels.py first")

rng = random.Random(SEED)
test = [p for p in unique if p.stem in OLD_MODEL_UNSEEN]
auto = [p for p in unique if not has_manual_vehicles(p.stem) and p.stem not in OLD_MODEL_SAW_AS_EMPTY]
rng.shuffle(auto)
test += auto[:EXTRA_TEST]
rest = [p for p in unique if p not in test]
rng.shuffle(rest)
splits = {"train": rest[VAL_PHOTOS:], "val": rest[:VAL_PHOTOS], "test": test}

if TRAINING_SET.exists() and any(TRAINING_SET.iterdir()):
    if not (TRAINING_SET / "data.yaml").exists():
        sys.exit(f"Stop: {TRAINING_SET} was not created by this script.")
    for sub in ("images", "labels"):
        shutil.rmtree(TRAINING_SET / sub, ignore_errors=True)

for split, items in splits.items():
    for sub in ("images", "labels"):
        (TRAINING_SET / sub / split).mkdir(parents=True, exist_ok=True)
    boxes = 0
    for photo in items:
        label = AUTO_LABELS / "labels" / f"{photo.stem}.txt"
        shutil.copy2(photo, TRAINING_SET / "images" / split / photo.name)
        shutil.copy2(label, TRAINING_SET / "labels" / split / label.name)
        boxes += len(read_boxes(label))
    print(f"{split}: {len(items)} photos, {boxes} boxes")

(TRAINING_SET / "data.yaml").write_text(
    f"path: {json.dumps(str(TRAINING_SET))}\ntrain: images/train\nval: images/val\ntest: images/test\n"
    f"names:\n  0: {json.dumps(CLASS_NAME)}\n")
