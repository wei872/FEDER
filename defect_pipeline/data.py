from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def imread_unicode(path: str | Path, flags: int = cv2.IMREAD_COLOR):
    """Read an image whose path may contain non-ASCII characters.

    ``cv2.imread`` on Windows relies on the narrow-character Win32 API and can
    fail for paths containing Chinese characters.  Reading the file bytes and
    decoding them in memory avoids that limitation.
    """
    path = Path(path)
    if not path.is_file():
        return None
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def imwrite_unicode(path: str | Path, image: np.ndarray) -> bool:
    """Write an image to a path that may contain non-ASCII characters."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".jpeg":
        suffix = ".jpg"
    if not suffix:
        suffix = ".png"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        return False
    path.write_bytes(encoded.tobytes())
    return True


@dataclass
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    cls: int


@dataclass
class Example:
    image_path: Path
    width: int
    height: int
    boxes: list[Box]
    is_normal: bool = False

    @property
    def has_defects(self) -> bool:
        return bool(self.boxes)


@dataclass
class CropRecord:
    image_path: Path
    box: tuple[float, float, float, float]
    label: int


def read_yolo_boxes(
    label_path: Path,
    nc: Optional[int] = None,
) -> list[tuple[int, float, float, float, float]]:
    """Read a YOLO label file.

    Returns a list of ``(class_id, cx, cy, width, height)`` tuples. Coordinates
    are normalized by image width/height, exactly as stored by YOLO.
    """

    boxes: list[tuple[int, float, float, float, float]] = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(
                    f"{label_path}:{line_no}: expected 5 values, got {len(parts)}"
                )
            cls = int(float(parts[0]))
            if nc is not None and not (0 <= cls < nc):
                raise ValueError(
                    f"{label_path}:{line_no}: class {cls} outside [0, {nc})"
                )
            cx, cy, width, height = map(float, parts[1:])
            boxes.append((cls, cx, cy, width, height))
    return boxes


def load_example(
    image_path: str | Path,
    label_path: Optional[str | Path] = None,
    nc: Optional[int] = None,
    is_normal: bool = False,
) -> Example:
    """Load an image and its YOLO boxes as pixel-coordinate ``Box`` objects."""

    image_path = Path(image_path)
    image = imread_unicode(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot read image: {image_path}")

    height, width = image.shape[:2]
    boxes: list[Box] = []

    if not is_normal:
        if label_path is None:
            raise FileNotFoundError(f"missing YOLO label for {image_path}")
        for cls, cx, cy, bw, bh in read_yolo_boxes(Path(label_path), nc=nc):
            x1 = (cx - bw / 2.0) * width
            y1 = (cy - bh / 2.0) * height
            x2 = (cx + bw / 2.0) * width
            y2 = (cy + bh / 2.0) * height

            x1 = max(0.0, min(float(width), x1))
            y1 = max(0.0, min(float(height), y1))
            x2 = max(0.0, min(float(width), x2))
            y2 = max(0.0, min(float(height), y2))

            if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                continue
            boxes.append(Box(x1=x1, y1=y1, x2=x2, y2=y2, cls=cls))

    return Example(
        image_path=image_path,
        width=width,
        height=height,
        boxes=boxes,
        is_normal=is_normal,
    )


def rasterize_mask(example: Example, margin: float = 0.0, dilation: int = 0) -> np.ndarray:
    """Rasterize YOLO boxes into a binary uint8 mask (0/255)."""

    mask = np.zeros((example.height, example.width), dtype=np.uint8)
    for box in example.boxes:
        x1 = int(np.floor(max(0.0, box.x1 - margin)))
        y1 = int(np.floor(max(0.0, box.y1 - margin)))
        x2 = int(np.ceil(min(float(example.width), box.x2 + margin)))
        y2 = int(np.ceil(min(float(example.height), box.y2 + margin)))
        if x2 <= x1 or y2 <= y1:
            continue
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, thickness=-1)

    if dilation > 0:
        mask = cv2.dilate(mask, np.ones((dilation, dilation), dtype=np.uint8))
    return mask


def mask_to_edge(mask: np.ndarray) -> np.ndarray:
    """Derive a binary edge map from a binary mask."""

    if mask.max() == 0:
        return np.zeros_like(mask)
    kernel = np.ones((3, 3), dtype=np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, kernel)


def write_mask(path: str | Path, mask: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not imwrite_unicode(path, mask):
        raise OSError(f"failed to write mask: {path}")


def crop_to_pil(
    image: np.ndarray,
    box: Sequence[float],
    margin: float = 0.05,
    size: int = 224,
    fill: tuple[int, int, int] = (0, 0, 0),
) -> Image.Image:
    """Crop a BGR OpenCV image, add margin, pad to a square, and return PIL RGB."""

    height, width = image.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)

    x1 = max(0.0, x1 - bw * margin)
    y1 = max(0.0, y1 - bh * margin)
    x2 = min(float(width), x2 + bw * margin)
    y2 = min(float(height), y2 + bh * margin)

    x1 = int(round(x1))
    y1 = int(round(y1))
    x2 = int(round(x2))
    y2 = int(round(y2))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"empty crop for box {box}")

    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        raise ValueError(f"empty crop for box {box}")

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)
    pil_image = ImageOps.pad(
        pil_image,
        (size, size),
        color=fill,
        method=Image.BILINEAR,
    )
    return pil_image


def build_transform(train: bool, image_size: int = 224):
    if train:
        augment = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=5, fill=0),
                transforms.ColorJitter(
                    brightness=0.15,
                    contrast=0.15,
                    saturation=0.15,
                    hue=0.02,
                ),
            ]
        )
    else:
        augment = transforms.Compose([])

    return transforms.Compose(
        [
            augment,
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


class CropDataset(Dataset):
    """Dataset of defect crops extracted from YOLO boxes."""

    def __init__(
        self,
        images_dir: str | Path,
        labels_dir: str | Path,
        image_size: int = 224,
        margin: float = 0.05,
        train: bool = False,
        nc: Optional[int] = None,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.image_size = image_size
        self.margin = margin
        self.records: list[CropRecord] = []

        for image_path in sorted(self.images_dir.iterdir()):
            if not image_path.is_file():
                continue
            if image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            label_path = self.labels_dir / f"{image_path.stem}.txt"
            if not label_path.exists():
                continue
            try:
                example = load_example(image_path, label_path, nc=nc)
            except (FileNotFoundError, ValueError):
                continue
            for box in example.boxes:
                self.records.append(
                    CropRecord(
                        image_path=image_path,
                        box=(box.x1, box.y1, box.x2, box.y2),
                        label=box.cls,
                    )
                )

        self.transform = build_transform(train=train, image_size=image_size)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        image = imread_unicode(record.image_path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"cannot read image: {record.image_path}")
        pil_image = crop_to_pil(
            image,
            record.box,
            margin=self.margin,
            size=self.image_size,
        )
        tensor = self.transform(pil_image)
        return tensor, record.label

    @property
    def labels(self) -> list[int]:
        return [record.label for record in self.records]
