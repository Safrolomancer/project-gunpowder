# Label photos with Grounding DINO. Manual CVAT boxes are kept.
# Photos the model is unsure about go to check_these_photos.txt
import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from settings import (AUTO_LABELS, LABELING_MODEL, MANUAL_LABELS, PHOTOS, VEHICLE_CLASSES,
                      list_photos, read_boxes)

PROMPT = "tank. military vehicle."
# tuned on the manually labeled photos
NORMAL_CONFIDENCE = 0.45  # normal photos
DENSE_CONFIDENCE = 0.20   # photos with dense rows of vehicles
DENSE_FROM = 10           # min objects for a dense photo
PARTLY_LABELED = {"Tank2"}  # not fully labeled in CVAT


def overlap(box, others):
    # IoU and share of each other box inside this one
    w = np.clip(np.minimum(box[2], others[:, 2]) - np.maximum(box[0], others[:, 0]), 0, None)
    h = np.clip(np.minimum(box[3], others[:, 3]) - np.maximum(box[1], others[:, 1]), 0, None)
    area = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    inter = w * h
    return inter / ((box[2] - box[0]) * (box[3] - box[1]) + area - inter), inter / area


def clean(boxes, confidence):
    # removes weak boxes, boxes around a whole group of vehicles, and repeats
    boxes = boxes[boxes[:, 4] >= confidence]
    boxes = boxes[np.argsort(-boxes[:, 4])]
    single = [b for b in boxes if (overlap(b, boxes)[1] > 0.8).sum() - 1 < 2]
    kept = []
    for b in single:
        if not kept or overlap(b, np.array(kept))[0].max() < 0.5:
            kept.append(b)
    return np.array(kept).reshape(-1, 5)


def choose_boxes(raw):
    # only weak boxes = noise
    dense = clean(raw, DENSE_CONFIDENCE)
    sure = len(raw) > 0 and raw[:, 4].max() >= NORMAL_CONFIDENCE
    return dense if sure and len(dense) >= DENSE_FROM else clean(raw, NORMAL_CONFIDENCE)


def load_labeler():
    snapshot = next((LABELING_MODEL / "hub/models--IDEA-Research--grounding-dino-base/snapshots").iterdir())
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(snapshot, local_files_only=True).to(device).eval()

    def detect(image):
        inputs = processor(images=image, text=PROMPT, return_tensors="pt").to(device)
        with torch.no_grad():
            output = model(**inputs)
        r = processor.post_process_grounded_object_detection(
            output, inputs["input_ids"], threshold=DENSE_CONFIDENCE, text_threshold=0.12,
            target_sizes=[image.size[::-1]])[0]
        return np.array([[*map(float, b), float(s)] for b, s in zip(r["boxes"].cpu(), r["scores"].cpu())]).reshape(-1, 5)

    return detect


def main():
    names = [n.strip() for n in (MANUAL_LABELS / "obj.names").read_text().splitlines() if n.strip()]
    for sub in ("labels", "previews"):
        (AUTO_LABELS / sub).mkdir(parents=True, exist_ok=True)
    detect = load_labeler()
    report, check = ["photo,manual_boxes,auto_boxes"], []

    for photo in list_photos(PHOTOS):
        image = Image.open(photo).convert("RGB")
        w, h = image.size
        manual = [[(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h, 1.0]
                  for c, x, y, bw, bh in read_boxes(MANUAL_LABELS / "obj_train_data" / f"{photo.stem}.txt")
                  if names[c] in VEHICLE_CLASSES]
        boxes, added = list(manual), 0
        if not manual or photo.stem in PARTLY_LABELED:
            for b in choose_boxes(detect(image)):
                if not manual or overlap(b, np.array(manual))[0].max() < 0.5:
                    boxes.append(b)
                    added += 1
        report.append(f"{photo.name},{len(manual)},{added}")
        label = AUTO_LABELS / "labels" / f"{photo.stem}.txt"
        if not boxes:
            check.append(photo.name)
            label.unlink(missing_ok=True)

        lines, draw = [], ImageDraw.Draw(image)
        for i, b in enumerate(boxes):
            x1, y1, x2, y2 = max(b[0], 0), max(b[1], 0), min(b[2], w), min(b[3], h)
            lines.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n")
            draw.rectangle([x1, y1, x2, y2], outline="lime" if i < len(manual) else "red", width=2)
        if boxes:
            label.write_text("".join(lines))
        image.save(AUTO_LABELS / "previews" / f"{photo.stem}.jpg", quality=90)

    (AUTO_LABELS / "report.csv").write_text("\n".join(report) + "\n")
    (AUTO_LABELS / "check_these_photos.txt").write_text("\n".join(check) + "\n")
    print("\n".join(report))
    print(f"Model is not sure, check by hand ({len(check)}): {', '.join(check)}")


if __name__ == "__main__":
    main()
