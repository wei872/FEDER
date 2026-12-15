"""End-to-end defect segmentation (FEDER) and target classification."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from .data import crop_to_pil, imread_unicode, imwrite_unicode
from .model import build_classifier


@dataclass
class ComponentRecord:
    component_label: int
    bbox: tuple[int, int, int, int]
    class_id: int
    score: float
    area: int


def load_fedef_model(
    checkpoint_path: str | Path,
    device: torch.device,
    channels: int = 96,
):
    """Load FEDER's binary segmentation model.

    The model definition lives in ``lib/Network.py``; it must be importable
    from the repository root (or on ``PYTHONPATH``).
    """

    try:
        from lib.Network import Network
    except ImportError as exc:
        raise RuntimeError(
            "cannot import lib.Network; restore the FEDER model definition "
            "(lib/Network.py) or adapt this loader to your model class"
        ) from exc

    model = Network(channels=channels)
    state = torch.load(str(checkpoint_path), map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def segment_image(
    model,
    image_path: str | Path,
    size: int = 384,
    threshold: float = 0.5,
    device: torch.device = torch.device("cpu"),
):
    """Run FEDER's binary segmentation head and return a 0/255 mask."""

    image = imread_unicode(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot read image: {image_path}")
    height, width = image.shape[:2]
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)

    transform = transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    tensor = transform(pil_image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(tensor)

    if isinstance(output, (tuple, list)):
        logits = output[4]
    else:
        logits = output
    prob = torch.sigmoid(logits)[0, 0].detach().cpu().numpy()
    prob = cv2.resize(prob, (width, height), interpolation=cv2.INTER_LINEAR)
    mask = (prob >= threshold).astype(np.uint8) * 255
    return mask, prob


def load_classifier(checkpoint_path: str | Path, device: torch.device):
    checkpoint = torch.load(str(checkpoint_path), map_location=device)
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        state = checkpoint["model"]
        num_classes = int(checkpoint.get("num_classes", 19))
        backbone = str(checkpoint.get("backbone", "resnet50"))
        image_size = int(checkpoint.get("image_size", 224))
        margin = float(checkpoint.get("margin", 0.05))
    else:
        state = checkpoint
        num_classes = 19
        backbone = "resnet50"
        image_size = 224
        margin = 0.05

    model = build_classifier(
        backbone=backbone,
        num_classes=num_classes,
        dropout=0.3,
        pretrained=False,
    )
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, num_classes, image_size, margin


def classify_components(
    image: np.ndarray,
    mask: np.ndarray,
    classifier,
    num_classes: int,
    image_size: int = 224,
    margin: float = 0.05,
    min_area: int = 20,
    device: torch.device = torch.device("cpu"),
) -> list[ComponentRecord]:
    """Classify each connected component of a binary defect mask."""

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    records: list[ComponentRecord] = []
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        box = (x, y, x + w, y + h)

        pil_image = crop_to_pil(image, box, margin=margin, size=image_size)
        tensor = transform(pil_image).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.softmax(classifier(tensor), dim=1)[0]
            score, class_id = torch.max(probs, dim=0)

        records.append(
            ComponentRecord(
                component_label=label_id,
                bbox=box,
                class_id=int(class_id.item()),
                score=float(score.item()),
                area=area,
            )
        )

    return records


def visualize(
    image: np.ndarray,
    mask: np.ndarray,
    records: list[ComponentRecord],
    out_path: str | Path,
    num_classes: int = 19,
) -> None:
    """Draw class-colored defect regions and bounding boxes."""

    labels = cv2.connectedComponents(mask, connectivity=8)[1]
    colored = np.zeros_like(image)
    palette = [
        (255, 0, 0),
        (0, 128, 255),
        (0, 255, 0),
        (255, 255, 0),
        (255, 0, 255),
        (0, 255, 255),
        (128, 0, 255),
        (255, 128, 0),
    ]

    for record in records:
        color = palette[record.class_id % len(palette)]
        component_mask = labels == record.component_label
        colored[component_mask] = color

    overlay = image.copy()
    colored_area = colored.max(axis=2) > 0
    overlay[colored_area] = cv2.addWeighted(
        image,
        0.65,
        colored,
        0.35,
        0,
    )[colored_area]

    for record in records:
        x1, y1, x2, y2 = record.bbox
        color = palette[record.class_id % len(palette)]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        label = f"{record.class_id}:{record.score:.2f}"
        cv2.putText(
            overlay,
            label,
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not imwrite_unicode(out_path, overlay):
        raise OSError(f"failed to write visualization: {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Segment defects with FEDER and classify connected regions."
    )
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--mask", type=Path, default=None, help="optional precomputed mask")
    parser.add_argument("--fedef-checkpoint", type=Path, default=None)
    parser.add_argument("--classifier", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("inference"))
    parser.add_argument("--min-area", type=int, default=20)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seg-size", type=int, default=384)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--margin", type=float, default=0.05)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    if args.mask is None and args.fedef_checkpoint is None:
        raise RuntimeError("provide --mask or --fedef-checkpoint")

    if args.mask is not None:
        mask = imread_unicode(args.mask, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"cannot read mask: {args.mask}")
    else:
        fedef = load_fedef_model(args.fedef_checkpoint, device)
        mask, _ = segment_image(
            fedef,
            args.image,
            size=args.seg_size,
            threshold=args.threshold,
            device=device,
        )

    image = imread_unicode(args.image, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot read image: {args.image}")

    classifier, num_classes, ckpt_image_size, ckpt_margin = load_classifier(
        args.classifier, device
    )
    records = classify_components(
        image=image,
        mask=mask,
        classifier=classifier,
        num_classes=num_classes,
        image_size=args.image_size or ckpt_image_size,
        margin=args.margin if args.margin is not None else ckpt_margin,
        min_area=args.min_area,
        device=device,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.image.stem
    csv_path = args.out_dir / f"{stem}_components.csv"
    vis_path = args.out_dir / f"{stem}_labeled.png"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["component", "x1", "y1", "x2", "y2", "area", "class_id", "score"])
        for record in records:
            x1, y1, x2, y2 = record.bbox
            writer.writerow(
                [
                    record.component_label,
                    x1,
                    y1,
                    x2,
                    y2,
                    record.area,
                    record.class_id,
                    f"{record.score:.4f}",
                ]
            )

    visualize(image, mask, records, vis_path, num_classes=num_classes)

    print(f"image: {args.image}")
    print(f"mask: {mask.shape[1]}x{mask.shape[0]}, components: {len(records)}")
    print(f"components csv: {csv_path}")
    print(f"visualization: {vis_path}")


if __name__ == "__main__":
    main()
