# Defect segmentation + classification pipeline

`defect_pipeline` connects textile defect data in YOLO format to FEDER and to a
separate 19-class defect classifier. The design is deliberately two-stage:

1. **FEDER** is fine-tuned as a *binary* foreground/background segmenter. Its
   output is a defect mask (plus an auxiliary edge map), not a 19-channel
   semantic segmentation.
2. A **19-class classifier** labels each connected component of the predicted
   mask. The class label comes from the YOLO annotation and is used when
   building classifier training crops.

```text
YOLO labels
   │  defect_pipeline.convert
   ▼
train/val/{Imgs, GT, Edge}
   │  Train.py  (FEDER, binary mask + edge)
   ▼
FEDER checkpoint
   │  defect_pipeline.infer
   ▼
defect mask ──► connected components ──► classifier ──► 19-class labels
   │                                                        │
   ▼                                                        ▼
*_labeled.png                                        *_components.csv
```

## 0. Prerequisites

Run all commands below from the repository root (`/home/user/FEDER`).

- Python 3.8 or newer.
- The FEDER model implementation in `lib/` (`Network.py`, `Modules.py`,
  `GatedConv.py`, `resnet.py`, `Res2Net_v1b.py`). `defect_pipeline.infer`
  imports `lib.Network` when loading a FEDER checkpoint.
- PyTorch, torchvision, timm, OpenCV, NumPy, Pillow and SciPy. A reference
  environment for this project is:

  | package | version |
  |---|---|
  | torch | 2.5.1+cu121 |
  | torchvision | 0.20.1+cu121 |
  | timm | 1.0.32 |
  | numpy | 2.2.6 |
  | opencv-python | 5.1.0.95 |
  | Pillow | 12.3.0 |
  | scipy | 1.15.3 |

- `Train.py` and `Test.py` are FEDER's original entry points with small
  PyTorch 2.x compatibility changes (`reduction='none'` instead of `reduce=`,
  `F.interpolate` instead of `F.upsample`). `Train.py` derives `device_ids`
  from the comma-separated `--gpu_id` argument, so a single GPU works with
  `--gpu_id 0`.
- `Train.py` imports `tensorboardX.SummaryWriter` for logging. Install
  `tensorboardX` (`pip install tensorboardX`) or replace those logging calls
  if TensorBoard output is not needed.

`requirements.txt` is the original conda lock file kept for Linux
reproduction. `requirements-windows.txt` is a minimal Windows/pip reference
list; it is not a requirement to downgrade an environment that already has
the versions above.

## 1. Input data layout

The converter expects the standard YOLO layout:

```text
D:/tyhn/source5_augmented/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
└── normal/                      # optional
    └── images/
        ├── train/
        └── val/
```

`images/` and `labels/` must correspond one-to-one by file stem. Each label
file contains one line per object:

```text
<class_id> <x_center> <y_center> <width> <height>
```

Coordinates are normalized by image width and height, and `class_id` is
zero-based (`0`–`18` for the 19 defect classes). An image may contain several
boxes and boxes may belong to different classes. A missing label file causes
the converter to stop with `FileNotFoundError`; an empty label file is treated
as an image without defects.

`normal/images/{train,val}` contains defect-free images. They are optional for
conversion but are recommended: they become all-zero mask/edge samples and
teach FEDER the background class.

## 2. Step 1 — Convert YOLO labels to FEDER directories

```bat
python -m defect_pipeline.convert --images-dir D:/tyhn/source5_augmented/images --labels-dir D:/tyhn/source5_augmented/labels --normal-images-dir D:/tyhn/source5_augmented/normal/images --out-dir D:/tyhn/fedef_data
```

This produces:

```text
D:/tyhn/fedef_data/
├── train/
│   ├── Imgs/
│   ├── GT/
│   └── Edge/
└── val/
    ├── Imgs/
    ├── GT/
    └── Edge/
```

Every image in `Imgs/` has a same-stem mask in `GT/` and an edge map in `Edge/`.
Each YOLO box is rasterized as a filled rectangle; overlapping boxes are merged
into one binary mask. The edge map is the morphological gradient of that mask.

Useful options:

| option | effect |
|---|---|
| `--copy` | copy images instead of creating symlinks (default: symlink) |
| `--ignore-normal` | do not add `normal/images/...` as all-zero samples |
| `--normal-images-dir DIR` | normal-image root; expected subfolders `train/`, `val/` |
| `--nc 19` | number of classes; class ids outside `[0, nc)` are rejected |

Notes:

- Symlinks are created by default. Use `--copy` if the output filesystem does
  not support them.
- Box-derived masks are rectangular approximations, not true defect contours.
  They are suitable for a first FEDER fine-tuning baseline, but pixel-level
  Dice/IoU against them measures agreement with the boxes. If you have polygon
  or pixel masks, replace `GT/` (and regenerate `Edge/`) with those masks;
  FEDER consumes them directly.

## 3. Step 2 — Fine-tune FEDER as a binary segmenter

```bat
python Train.py --epoch 160 --lr 1e-4 --batchsize 36 --trainsize 384 --train_root D:/tyhn/fedef_data/train --val_root D:/tyhn/fedef_data/val --save_path D:/tyhn/snapshot/fedef_fabric/ --gpu_id 0
```

`--train_root` and `--val_root` point at the split roots produced above; the
script appends `Imgs/`, `GT/` and `Edge/` itself. `--save_path` must end with
`/` because the script concatenates file names directly.

Checkpoints and logs:

```text
D:/tyhn/snapshot/fedef_fabric/
├── Net_epoch_best.pth     # lowest validation MAE
├── Net_epoch_<n>.pth      # periodic/end-of-epoch snapshots
├── log.log
└── summary/               # TensorBoard events
```

`--gpu_id` controls `CUDA_VISIBLE_DEVICES`: `--gpu_id 0` selects one physical
GPU, `--gpu_id 0,1` selects two. The `device_ids` passed to `DataParallel` are
the visible indices (`0`, or `0,1`), not physical device numbers.

The validation metric is MAE between the prediction and the box-derived mask;
it is useful for comparing runs but is not a contour-quality metric. The
`Edge/` maps are morphological gradients of rectangles, not learned defect
boundaries, so keep their loss weight in mind when interpreting edge quality.

## 4. Step 3 — Train the 19-class target classifier

```bat
python -m defect_pipeline.train_classifier --train-images D:/tyhn/source5_augmented/images/train --train-labels D:/tyhn/source5_augmented/labels/train --val-images D:/tyhn/source5_augmented/images/val --val-labels D:/tyhn/source5_augmented/labels/val --out D:/tyhn/snapshot/classifier.pth
```

Each YOLO box produces one training crop, so an image with several defects
contributes several samples. The crop keeps the box aspect ratio, adds a small
margin (default 5%), and is padded to a 224×224 square. Training augmentation
is limited to horizontal flipping, ±5° rotation and mild color jitter. The
label is the box's `class_id`.

The classifier is independent of FEDER: it is trained on ground-truth crops,
while at inference time it receives crops cut from the FEDER mask. Common
options:

| option | effect |
|---|---|
| `--backbone resnet18` / `resnet50` | default `resnet50`; `resnet18` is faster |
| `--image-size 224` | input size; must match the value used at inference |
| `--margin 0.05` | relative border added around each crop |
| `--epochs 100` | training epochs |
| `--no-class-weights` | disable automatic inverse-frequency class weights |
| `--label-smoothing 0.05` | label-smoothing value (set `0` to disable) |
| `--device cuda` | device override; default is CUDA if available, else CPU |

The checkpoint stores `num_classes`, `backbone`, `image_size` and `margin`
alongside the weights. `infer.py` restores `num_classes` and `backbone` from
it; if you trained with a non-default `--image-size` or `--margin`, pass the
same values to `infer.py` (or use `--image-size 0` to fall back to the stored
size). Class weights are computed from the training labels unless disabled;
this is useful because the 19 defect types are usually imbalanced.

## 5. Step 4 — Test: segment and classify an image

```bat
python -m defect_pipeline.infer --image D:/tyhn/source5_augmented/images/val/example.jpg --fedef-checkpoint D:/tyhn/snapshot/fedef_fabric/Net_epoch_best.pth --classifier D:/tyhn/snapshot/classifier.pth --out-dir D:/tyhn/results
```

The script runs FEDER on the image, thresholds the foreground probability at
`--threshold` (default 0.5), extracts connected components, filters tiny
components, crops each one, and assigns the classifier's top-1 class. It writes:

```text
D:/tyhn/results/
├── example_components.csv
└── example_labeled.png
```

`example_components.csv` has one row per component with columns
`component, x1, y1, x2, y2, area, class_id, score`. `class_id` follows the
zero-based YOLO class ids; `score` is the classifier's softmax probability.
`example_labeled.png` overlays class-colored regions and bounding boxes on the
original image.

Useful options:

| option | effect |
|---|---|
| `--mask MASK.png` | skip FEDER and use a precomputed binary mask |
| `--fedef-checkpoint PATH` | FEDER weights; required unless `--mask` is given |
| `--classifier PATH` | 19-class classifier checkpoint (required) |
| `--threshold 0.5` | FEDER foreground threshold |
| `--min-area 20` | drop components smaller than this many pixels |
| `--seg-size 384` | FEDER input resolution (matches training) |
| `--image-size 224` | classifier input size |
| `--margin 0.05` | crop margin used at inference |
| `--device cuda` | device override |

Inference handles one image per invocation. To process a directory, call it
once per image (for example from a `for` loop); there is no batch mode.

## 6. Known limitations

- **Touching defects merge.** A binary mask cannot separate adjacent defects of
  different classes; connected-component analysis returns one region. YOLO
  boxes could be used as an instance-splitting fallback, but that logic is not
  implemented here.
- **Rectangular supervision.** Box masks describe bounding boxes, not outlines.
  Dice/IoU against `GT/` is therefore a box-overlap metric. Pixel-level
  contour accuracy requires polygon or pixel annotations.
- **Train/test domain gap.** The classifier is trained on clean crops from
  ground-truth boxes but at inference receives crops from a predicted mask.
  False positives from FEDER can become classifier predictions; the classifier
  has not seen background crops as negatives.
- **Normal images are segmentation negatives only.** They are written as
  all-zero masks for FEDER and are not used to train the 19-class classifier.
  If false positives remain, add hard-negative crops or a separate `normal`
  class rather than reusing the all-zero samples as classifier negatives.
- **Edge maps are approximate.** `mask_to_edge` produces a morphological
  gradient of the rectangle mask, not a learned contour.
