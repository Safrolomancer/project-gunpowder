# Rename new photos to Test1, Test2, ...
# Only prints the new names unless --apply is used
import argparse
import sys
from pathlib import Path

from settings import PHOTOS, TEST_PHOTOS, list_photos

parser = argparse.ArgumentParser(description="Rename new photos")
parser.add_argument("--folder", type=Path, default=TEST_PHOTOS)
parser.add_argument("--name", default="Test")
parser.add_argument("--apply", action="store_true", help="actually rename the files")
args = parser.parse_args()

if args.folder.resolve() == PHOTOS.resolve():
    sys.exit("Stop: dataset photos must not be renamed, they would no longer match their labels.")

taken = {p.stem.lower() for p in list_photos(args.folder)} | {p.stem.lower() for p in list_photos(PHOTOS)}
number = 1
for photo in list_photos(args.folder):
    if photo.stem.lower().startswith(args.name.lower()) and photo.stem[len(args.name):].isdigit():
        continue  # already renamed
    while f"{args.name}{number}".lower() in taken:
        number += 1
    target = photo.with_name(f"{args.name}{number}{photo.suffix.lower()}")
    taken.add(target.stem.lower())
    print(f"{photo.name} -> {target.name}")
    if args.apply:
        photo.rename(target)
if not args.apply:
    print("This is only a preview. Add --apply to rename.")
