# Train YOLO on Dataset/4_training_set
import argparse
import shutil

import torch
from ultralytics import YOLO

from settings import NEW_MODEL, START_MODEL, TRAINING_HISTORY, TRAINING_SET

parser = argparse.ArgumentParser(description="Train the model")
parser.add_argument("--epochs", type=int, default=35)
parser.add_argument("--freeze", type=int, default=10, help="how many first layers to keep unchanged (0 = train everything)")
parser.add_argument("--lr", type=float, default=0.001, help="learning rate")
parser.add_argument("--name", default="v2_new_military_vehicle", help="folder in training_history")
parser.add_argument("--no-save-model", action="store_true", help="trial run: do not replace the model in models/")
args = parser.parse_args()

model = YOLO(START_MODEL)
model.train(
    data=str(TRAINING_SET / "data.yaml"), epochs=args.epochs, imgsz=640, batch=8,
    device="mps" if torch.backends.mps.is_available() else "cpu",
    optimizer="AdamW", lr0=args.lr, warmup_epochs=2, warmup_bias_lr=args.lr,
    freeze=args.freeze, close_mosaic=10, seed=42, workers=4, max_det=300, verbose=False,
    project=str(TRAINING_HISTORY), name=args.name, exist_ok=False,
)
if not args.no_save_model:
    shutil.copy2(model.trainer.best, NEW_MODEL)
    print(f"New model: {NEW_MODEL}")
