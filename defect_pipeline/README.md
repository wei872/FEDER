# Defect segmentation + classification pipeline

This package connects the existing YOLO-format textile data to a
FEDER-style binary defect segmenter and a separate 19-class target classifier.

The pipeline has three stages:

1. Convert YOLO boxes into FEDER's expected `Imgs / GT / Edge` directories.
2. Fine-tune FEDER as a binary defect-vs-background segmenter.
3. Crop each predicted defect component and classify it with a 19-class
   classifier.

## 1. Convert YOLO labels

```bash
python -m defect_pipeline.convert \
  --images-dir D:/tyhn/source5_augmented/images \
  --labels-dir D:/tyhn/source5_augmented/labels \
  --normal-images-dir D:/tyhn/source5_augmented/normal/images \
  --out-dir D:/tyhn/fedef_data
```

This creates:

```text
D:/tyhn/fedef_data/
  train/Imgs, train/GT, train/Edge
  val/Imgs, val/GT, val/Edge
```

Each YOLO box is rasterized into a filled rectangle mask. Normal images are
written as all-zero masks and all-zero edges. Images are symlinked by default;
pass `--copy` if the target filesystem does not support symlinks.

Important: box-derived masks are rectangular approximations, not true defect
contours. They are sufficient for a first FEDER fine-tuning baseline, but
pixel-level segmentation quality is limited by the box annotations. If you have
pixel masks, replace the `GT/` folder with those masks; FEDER will use them
directly.

## 2. Fine-tune FEDER

FEDER's original training script expects exactly the directory layout produced
above. After restoring the missing `lib/Network.py` and installing the
requirements, run:

```bash
python Train.py \
  --epoch 160 \
  --lr 1e-4 \
  --batchsize 36 \
  --trainsize 384 \
  --train_root D:/tyhn/fedef_data/train \
  --val_root D:/tyhn/fedef_data/val \
  --save_path D:/tyhn/snapshot/fedef_fabric/
```

`Train.py` derives `device_ids` from `--gpu_id`; for a single GPU use
`--gpu_id 0`, and for two GPUs use `--gpu_id 0,1`. The generated `Edge/` maps
are morphological gradients of the box masks; they are useful for a first run
but are not true defect contours.

## 3. Train the 19-class classifier

```bash
python -m defect_pipeline.train_classifier \
  --train-images D:/tyhn/source5_augmented/images/train \
  --train-labels D:/tyhn/source5_augmented/labels/train \
  --val-images D:/tyhn/source5_augmented/images/val \
  --val-labels D:/tyhn/source5_augmented/labels/val \
  --out D:/tyhn/snapshot/classifier.pth
```

The classifier sees crops extracted from the ground-truth YOLO boxes. It is
trained independently of FEDER; at inference time, FEDER proposes defect
regions and the classifier assigns each region a class.

## 4. Run segmentation + classification

```bash
python -m defect_pipeline.infer \
  --image D:/tyhn/source5_augmented/images/val/example.jpg \
  --fedef-checkpoint D:/tyhn/snapshot/fedef_fabric/Net_epoch_best.pth \
  --classifier D:/tyhn/snapshot/classifier.pth \
  --out-dir D:/tyhn/results
```

The script writes:

- `example_components.csv` — one row per connected defect component;
- `example_labeled.png` — class-colored defect regions and bounding boxes.

If you already have a mask, pass `--mask path/to/mask.png` instead of
`--fedef-checkpoint`; the classifier stage is the same.

## Known limitations

- FEDER's binary mask cannot separate touching defects of different classes.
  Connected components may merge; YOLO boxes can be used as a fallback for
  instance splitting.
- Box-derived masks are rectangular approximations. Pixel-level Dice/IoU
  against box masks measures agreement with the boxes, not true contour
  accuracy.
- The classifier is trained only on defect crops. Normal images are used as
  background samples for FEDER, not as classifier negatives; if false positives
  remain, add hard-negative crops or a `normal` class.
