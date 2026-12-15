"""Train a 19-class defect classifier on crops extracted from YOLO boxes."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data import CropDataset
from .model import accuracy, build_classifier, class_weights_from_labels, macro_f1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a defect-type classifier from YOLO crops."
    )
    parser.add_argument("--train-images", type=Path, required=True)
    parser.add_argument("--train-labels", type=Path, required=True)
    parser.add_argument("--val-images", type=Path, required=True)
    parser.add_argument("--val-labels", type=Path, required=True)
    parser.add_argument("--num-classes", type=int, default=19)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batchsize", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--margin", type=float, default=0.05)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("classifier.pth"))
    parser.add_argument("--backbone", choices=("resnet18", "resnet50"), default="resnet50")
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    train_ds = CropDataset(
        images_dir=args.train_images,
        labels_dir=args.train_labels,
        image_size=args.image_size,
        margin=args.margin,
        train=True,
    )
    val_ds = CropDataset(
        images_dir=args.val_images,
        labels_dir=args.val_labels,
        image_size=args.image_size,
        margin=args.margin,
        train=False,
    )

    if len(train_ds) == 0:
        raise RuntimeError("training dataset is empty; check images/ and labels/ paths")
    if len(val_ds) == 0:
        raise RuntimeError("validation dataset is empty; check images/ and labels/ paths")

    num_classes = args.num_classes
    train_labels = train_ds.labels
    if train_labels:
        inferred = max(train_labels) + 1
        if inferred > num_classes:
            raise RuntimeError(
                f"labels contain class id {inferred - 1}, but --num-classes={num_classes}"
            )

    class_weights = None
    if not args.no_class_weights:
        class_weights = class_weights_from_labels(train_labels, num_classes)
        print(f"class weights: {class_weights.tolist()}")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batchsize,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batchsize,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = build_classifier(
        backbone=args.backbone,
        num_classes=num_classes,
        dropout=args.dropout,
        pretrained=True,
    ).to(device)

    criterion_kwargs = {}
    if class_weights is not None:
        criterion_kwargs["weight"] = class_weights.to(device)
    try:
        criterion = nn.CrossEntropyLoss(
            label_smoothing=args.label_smoothing,
            **criterion_kwargs,
        )
    except TypeError:
        # PyTorch < 1.10 does not support label_smoothing.
        criterion = nn.CrossEntropyLoss(**criterion_kwargs)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, args.epochs),
    )

    best_accuracy = -1.0
    best_path = args.out
    Path(best_path).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * images.size(0)
            seen += images.size(0)

        scheduler.step()
        train_loss = running_loss / max(1, seen)

        model.eval()
        all_true: list[int] = []
        all_pred: list[int] = []
        val_loss = 0.0
        val_seen = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                logits = model(images)
                loss = criterion(logits, labels)
                val_loss += float(loss.item()) * images.size(0)
                val_seen += images.size(0)
                preds = logits.argmax(dim=1).cpu().numpy()
                all_true.extend(labels.cpu().numpy().tolist())
                all_pred.extend(preds.tolist())

        val_loss /= max(1, val_seen)
        val_acc = accuracy(np.asarray(all_true), np.asarray(all_pred))
        val_f1 = macro_f1(np.asarray(all_true), np.asarray(all_pred), num_classes)

        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_acc={val_acc:.4f} val_macro_f1={val_f1:.4f}"
        )

        if val_acc > best_accuracy:
            best_accuracy = val_acc
            torch.save(
                {
                    "model": model.state_dict(),
                    "num_classes": num_classes,
                    "backbone": args.backbone,
                    "image_size": args.image_size,
                    "margin": args.margin,
                },
                best_path,
            )
            print(f"saved best checkpoint -> {best_path}")

    print(f"done. best validation accuracy: {best_accuracy:.4f}")


if __name__ == "__main__":
    main()
