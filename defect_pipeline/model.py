from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torchvision import models


def build_classifier(
    backbone: str = "resnet50",
    num_classes: int = 19,
    dropout: float = 0.3,
    pretrained: bool = True,
) -> nn.Module:
    """Build a classifier with a pretrained ImageNet backbone."""

    if backbone not in {"resnet18", "resnet50"}:
        raise ValueError(f"unsupported backbone: {backbone}")

    if backbone == "resnet18":
        try:
            model = models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        except TypeError:
            model = models.resnet18(pretrained=pretrained)
        in_features = model.fc.in_features
    else:
        try:
            model = models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
        except TypeError:
            model = models.resnet50(pretrained=pretrained)
        in_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def class_weights_from_labels(
    labels: list[int],
    num_classes: int,
) -> torch.Tensor:
    """Return balanced class weights, normalized to mean 1."""

    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes)
    counts = np.maximum(counts.astype(np.float64), 1.0)
    weights = len(labels) / (float(num_classes) * counts)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.size == 0:
        return 0.0
    return float((y_true == y_pred).mean())


def macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
) -> float:
    """Macro-averaged F1 score over ``num_classes`` classes."""

    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.size == 0:
        return 0.0

    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(confusion, (y_true, y_pred), 1)

    scores = []
    for cls in range(num_classes):
        tp = int(confusion[cls, cls])
        fp = int(confusion[:, cls].sum() - tp)
        fn = int(confusion[cls, :].sum() - tp)
        if tp + fp + fn == 0:
            continue
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2.0 * precision * recall / (precision + recall)
        scores.append(f1)

    return float(np.mean(scores)) if scores else 0.0
