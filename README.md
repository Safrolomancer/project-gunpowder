# Project Gunpowder

YOLO model that finds military vehicles in photos. One class: `Military vehicle` (tanks, IFVs, artillery).

## Usage

Put photos in `Dataset/5_photos_for_testing` and run:

```
.venv/bin/python scripts/5_find_vehicles.py
```

Photos with boxes are saved to `results/`.

To miss fewer vehicles, add `--accurate`. It uses Grounding DINO instead of the YOLO model, takes about a second per photo and needs the model in `models/auto_labeling` (about 900 MB, not in this repository).

```
.venv/bin/python scripts/5_find_vehicles.py --accurate
```

Labels:

- `Military vehicle` - tanks, IFVs and artillery, found by `v2_new_military_vehicle.pt`, or by Grounding DINO with `--accurate`
- `Person`, `Aircraft` - found by the base YOLO model, not trained on this dataset. Very small people are usually missed.

## Training

```
.venv/bin/python scripts/1_make_auto_labels.py
.venv/bin/python scripts/2_build_training_set.py
.venv/bin/python scripts/3_train_model.py
.venv/bin/python scripts/4_compare_models.py
```

Script 3 overwrites `models/v2_new_military_vehicle.pt`.

Photos without manual boxes are labeled with Grounding DINO. In `Dataset/3_labels_v2_auto/previews` green boxes are manual and red ones are automatic. Fix labels in CVAT, not in `3_labels_v2_auto`, because script 1 overwrites that folder.

## Folders

- `Dataset/1_photos_original` - original photos, don't rename (labels use the same names)
- `Dataset/2_labels_manual_CVAT` - manual labels
- `Dataset/3_labels_v2_auto` - manual + automatic labels
- `Dataset/4_training_set` - train / val / test, made by script 2
- `Dataset/5_photos_for_testing` - new photos
- `models` - `v2_new_military_vehicle.pt` (current), `v1_old_tank.pt` (old), `start_yolo11n.pt` (base YOLO)
- `scripts` - paths are in `settings.py`
- `training_history` - training runs
- `results` - detections and model comparison
- `archive` - old files

## Results

14 test photos, not used in training:

| Model | Precision | Recall | mAP50 |
|---|---|---|---|
| v1 | 0.43 | 0.37 | 0.32 |
| v2 | 0.54 | 0.47 | 0.48 |

Only 6 of them have manual labels, the other 8 were labeled automatically, so the numbers are approximate.
