"""Convert YOLO-format defect data into FEDER-style train/val directories.

FEDER's training script expects::

    <root>/Imgs/<image>.jpg
    <root>/GT/<image>.png
    <root>/Edge/<image>.png

This module builds those directories from YOLO boxes.  A box is rasterized
into a filled rectangle mask; this is the only pixel-level supervision that
can be derived from box annotations.  Normal images are written as all-zero
masks and edges.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Optional

import numpy as np

from .data import (
    IMAGE_SUFFIXES,
    load_example,
    mask_to_edge,
    rasterize_mask,
    write_mask,
)


def link_or_copy(src: Path, dst: Path, copy: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        shutil.copy2(src, dst)
        return
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def prepare_split(
    images_dir: Path,
    labels_dir: Path,
    normal_dir: Optional[Path],
    out_root: Path,
    split: str,
    nc: int,
    copy: bool,
    include_normal: bool,
) -> tuple[int, int, int]:
    split_out = out_root / split
    for sub in ("Imgs", "GT", "Edge"):
        (split_out / sub).mkdir(parents=True, exist_ok=True)

    image_count = 0
    box_count = 0
    normal_count = 0

    for image_path in sorted(images_dir.iterdir()):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue

        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            raise FileNotFoundError(
                f"missing YOLO label for {image_path}; expected {label_path}"
            )

        example = load_example(image_path, label_path, nc=nc)
        mask = rasterize_mask(example)
        edge = mask_to_edge(mask)
        dst_image = split_out / "Imgs" / image_path.name
        dst_mask = split_out / "GT" / f"{image_path.stem}.png"
        dst_edge = split_out / "Edge" / f"{image_path.stem}.png"

        link_or_copy(image_path, dst_image, copy=copy)
        write_mask(dst_mask, mask)
        write_mask(dst_edge, edge)

        image_count += 1
        box_count += len(example.boxes)

    if include_normal and normal_dir is not None:
        normal_split = Path(normal_dir)
        if normal_split.exists():
            for image_path in sorted(normal_split.iterdir()):
                if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                example = load_example(image_path, is_normal=True)
                mask = np.zeros((example.height, example.width), dtype=np.uint8)
                edge = np.zeros_like(mask)
                dst_image = split_out / "Imgs" / image_path.name
                dst_mask = split_out / "GT" / f"{image_path.stem}.png"
                dst_edge = split_out / "Edge" / f"{image_path.stem}.png"

                link_or_copy(image_path, dst_image, copy=copy)
                write_mask(dst_mask, mask)
                write_mask(dst_edge, edge)
                normal_count += 1

    return image_count, box_count, normal_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert YOLO boxes into FEDER train/val directories."
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        required=True,
        help="directory containing train/ and val/ image folders",
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        required=True,
        help="directory containing train/ and val/ YOLO label folders",
    )
    parser.add_argument(
        "--normal-images-dir",
        type=Path,
        default=None,
        help="optional directory containing normal/train and normal/val images",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="output root; will contain train/ and val/ FEDER directories",
    )
    parser.add_argument(
        "--nc",
        type=int,
        default=19,
        help="number of defect classes (default: 19)",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="copy images instead of creating symlinks",
    )
    parser.add_argument(
        "--ignore-normal",
        action="store_true",
        help="do not add normal images as all-zero samples",
    )
    args = parser.parse_args()

    images_dir = args.images_dir
    labels_dir = args.labels_dir
    normal_dir = args.normal_images_dir
    out_root = args.out_dir
    out_root.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val"):
        if not (images_dir / split).exists():
            continue
        image_count, box_count, normal_count = prepare_split(
            images_dir=images_dir / split,
            labels_dir=labels_dir / split,
            normal_dir=normal_dir / split if normal_dir is not None else None,
            out_root=out_root,
            split=split,
            nc=args.nc,
            copy=args.copy,
            include_normal=not args.ignore_normal,
        )
        print(
            f"[{split}] images={image_count} boxes={box_count} "
            f"normal={normal_count} -> {out_root / split}"
        )


if __name__ == "__main__":
    main()
