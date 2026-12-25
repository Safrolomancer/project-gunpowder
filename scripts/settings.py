# paths and settings used by all scripts
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
DATASET = PROJECT / "Dataset"
MODELS = PROJECT / "models"

PHOTOS = DATASET / "1_photos_original"
MANUAL_LABELS = DATASET / "2_labels_manual_CVAT"
AUTO_LABELS = DATASET / "3_labels_v2_auto"
TRAINING_SET = DATASET / "4_training_set"
TEST_PHOTOS = DATASET / "5_photos_for_testing"

START_MODEL = MODELS / "start_yolo11n.pt"
OLD_MODEL = MODELS / "v1_old_tank.pt"
NEW_MODEL = MODELS / "v2_new_military_vehicle.pt"
LABELING_MODEL = MODELS / "auto_labeling"

TRAINING_HISTORY = PROJECT / "training_history"
RESULTS = PROJECT / "results"

CLASS_NAME = "Military vehicle"
VEHICLE_CLASSES = {"Tank", "Infantry Fighting Vehicle", "Artillery"}
PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def list_photos(folder):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in PHOTO_TYPES)


def read_boxes(path):
    # boxes from a YOLO file: [class, x, y, width, height], coordinates from 0 to 1
    if not path.exists():
        return []
    return [[int(r[0]), *map(float, r[1:5])] for r in map(str.split, path.read_text().splitlines()) if r]
