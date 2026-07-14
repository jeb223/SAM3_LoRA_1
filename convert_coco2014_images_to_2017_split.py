#!/usr/bin/env python3
"""Build a COCO2017-style image directory from COCO2014 image archives.

COCO2017 uses a new train/val split over images that are present in the
COCO2014 train/val image archives. This script uses the official 2017
annotation JSON files to select the correct image ids, then copies images from
train2014.zip and val2014.zip into train2017/ and val2017/.
"""

import argparse
import json
import re
import shutil
import zipfile
from pathlib import Path


IMAGE_ID_RE = re.compile(r"(?:COCO_(?:train|val)2014_)?(\d{12})\.jpg$", re.IGNORECASE)


def copy_fileobj(src, dst):
    shutil.copyfileobj(src, dst, length=1024 * 1024)


def extract_annotations(annotation_zip_path: Path, output_root: Path) -> None:
    annotations_dir = output_root / "annotations"
    annotations_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(annotation_zip_path) as ann_zip:
        for name in ann_zip.namelist():
            if not name.startswith("annotations/") or name.endswith("/"):
                continue
            dst = output_root / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            with ann_zip.open(name) as src, dst.open("wb") as out:
                copy_fileobj(src, out)
    print("Extracted 2017 annotations")


def build_2014_image_lookup(train_zip_path: Path, val_zip_path: Path):
    lookup = {}
    zip_paths = {"train2014": train_zip_path, "val2014": val_zip_path}

    for split, zip_path in zip_paths.items():
        with zipfile.ZipFile(zip_path) as image_zip:
            count = 0
            for member in image_zip.namelist():
                if not member.lower().endswith(".jpg"):
                    continue
                match = IMAGE_ID_RE.search(Path(member).name)
                if not match:
                    continue
                lookup[int(match.group(1))] = (split, member)
                count += 1
            print(f"Indexed {count} images from {zip_path.name}")

    print(f"Indexed unique image ids: {len(lookup)}")
    return lookup, zip_paths


def load_2017_split_images(annotation_zip_path: Path, lookup):
    split_images = {}
    with zipfile.ZipFile(annotation_zip_path) as ann_zip:
        for split in ["train2017", "val2017"]:
            ann_name = f"annotations/instances_{split}.json"
            with ann_zip.open(ann_name) as src:
                data = json.load(src)
            images = data["images"]
            missing = [image["id"] for image in images if image["id"] not in lookup]
            if missing:
                raise RuntimeError(
                    f"Missing {len(missing)} images for {split}; sample={missing[:10]}"
                )
            split_images[split] = images
            print(f"{split}: {len(images)} images, missing=0")
    return split_images


def copy_split_images(output_root: Path, split_images, lookup, zip_paths) -> None:
    opened = {key: zipfile.ZipFile(path) for key, path in zip_paths.items()}
    try:
        for split, images in split_images.items():
            target_dir = output_root / split
            target_dir.mkdir(parents=True, exist_ok=True)
            copied = 0
            skipped = 0

            for index, image in enumerate(images, 1):
                target = target_dir / image["file_name"]
                if target.exists() and target.stat().st_size > 0:
                    skipped += 1
                else:
                    src_split, member = lookup[image["id"]]
                    tmp = target.with_suffix(target.suffix + ".tmp")
                    with opened[src_split].open(member) as src, tmp.open("wb") as out:
                        copy_fileobj(src, out)
                    tmp.replace(target)
                    copied += 1

                if index % 5000 == 0 or index == len(images):
                    print(
                        f"{split}: {index}/{len(images)} processed, "
                        f"copied={copied}, skipped={skipped}"
                    )
    finally:
        for image_zip in opened.values():
            image_zip.close()


def verify_output(output_root: Path, split_images) -> None:
    for split in ["train2017", "val2017"]:
        count = sum(1 for _ in (output_root / split).glob("*.jpg"))
        expected = len(split_images[split])
        print(f"VERIFY {split}: files={count}, expected={expected}")
        if count != expected:
            raise RuntimeError(f"Count mismatch for {split}: {count} != {expected}")

    for name in ["instances_train2017.json", "instances_val2017.json"]:
        path = output_root / "annotations" / name
        print(
            f"VERIFY annotation: {path.name}, exists={path.exists()}, "
            f"size={path.stat().st_size if path.exists() else 0}"
        )
        if not path.exists():
            raise RuntimeError(f"Missing annotation file: {path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create COCO2017 train/val image folders from COCO2014 zip files."
    )
    parser.add_argument(
        "--source-dir",
        default=r"E:\迅雷下载",
        help="Directory containing train2014.zip, val2014.zip, and annotations_trainval2017.zip.",
    )
    parser.add_argument(
        "--output-dir",
        default=r"E:\SAM3_LoRA\data\coco2017_from_2014",
        help="Output COCO2017-style dataset directory.",
    )
    parser.add_argument("--train-zip", default="train2014.zip")
    parser.add_argument("--val-zip", default="val2014.zip")
    parser.add_argument("--annotations-zip", default="annotations_trainval2017.zip")
    return parser.parse_args()


def main():
    args = parse_args()
    source_dir = Path(args.source_dir)
    output_root = Path(args.output_dir)

    train_zip_path = source_dir / args.train_zip
    val_zip_path = source_dir / args.val_zip
    annotation_zip_path = source_dir / args.annotations_zip

    for path in [train_zip_path, val_zip_path, annotation_zip_path]:
        if not path.exists():
            raise FileNotFoundError(path)

    output_root.mkdir(parents=True, exist_ok=True)
    print(f"Output: {output_root}")

    extract_annotations(annotation_zip_path, output_root)
    lookup, zip_paths = build_2014_image_lookup(train_zip_path, val_zip_path)
    split_images = load_2017_split_images(annotation_zip_path, lookup)
    copy_split_images(output_root, split_images, lookup, zip_paths)
    verify_output(output_root, split_images)
    print("DONE")


if __name__ == "__main__":
    main()
