# 缺陷分割 + 目标级分类流水线

`defect_pipeline` 用于把 YOLO 格式的纺织缺陷数据接入 FEDER，并与一个独立的
19 类缺陷分类器组合。整个流程刻意分为两个阶段：

1. **FEDER** 被微调为*二值*前景/背景分割器。它的输出是缺陷 mask（以及辅助的
   边缘图），而不是 19 通道的语义分割图。
2. **19 类分类器** 对预测 mask 中的每个连通域（即每个检测到的缺陷目标）单独
   裁剪并判断类别，而不是对整张图做一次分类。类别标签来自 YOLO 标注，只用于
   构造分类器的训练样本。

```text
YOLO 标签
   │ defect_pipeline.convert
   ▼
train/val/{Imgs, GT, Edge}
   │ Train.py（FEDER 二值分割）
   ▼
FEDER checkpoint
   │ defect_pipeline.infer
   ▼
缺陷 mask ──► 连通域 ──► 分类器 ──► 19 类标签
   │                                      │
   ▼                                      ▼
*_labeled.png                      *_components.csv
```

## 0. 前置条件

以下命令均应在仓库根目录（`/home/user/FEDER`）执行。

- Python 3.8 或更高版本。
- `lib/` 中的 FEDER 模型实现：`Network.py`、`Modules.py`、`GatedConv.py`、
  `resnet.py`、`Res2Net_v1b.py`。`defect_pipeline.infer` 在加载 FEDER
  checkpoint 时会导入 `lib.Network`。
- PyTorch、torchvision、timm、OpenCV、NumPy、Pillow 和 SciPy。当前参考环境如下：

  | 软件包 | 版本 |
  |---|---|
  | torch | 2.5.1+cu121 |
  | torchvision | 0.20.1+cu121 |
  | timm | 1.0.32 |
  | numpy | 2.2.6 |
  | opencv-python | 5.1.0.95 |
  | Pillow | 12.3.0 |
  | scipy | 1.15.3 |

- `Train.py` 和 `Test.py` 是 FEDER 的原始入口，仅做了少量 PyTorch 2.x 兼容性修改
  （`reduce=` → `reduction='none'`、`F.upsample` → `F.interpolate`）。
  `Train.py` 会根据逗号分隔的 `--gpu_id` 派生 `device_ids`，因此单卡
  `--gpu_id 0` 即可运行。
- `Train.py` 通过 `tensorboardX.SummaryWriter` 记录日志。若不需要 TensorBoard
  输出，需要安装 `tensorboardX`（`pip install tensorboardX`），或替换对应的
  日志调用。

`requirements.txt` 是原项目保留的 conda 锁文件，用于 Linux 环境复现；
`requirements-windows.txt` 是面向 Windows/pip 的最小参考清单，并不表示需要把
已经安装好的环境降级到这些版本。

## 1. 输入数据布局

转换器期望标准 YOLO 目录结构：

```text
D:/tyhn/source5_augmented/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
└── normal/                      # 可选
    └── images/
        ├── train/
        └── val/
```

`images/` 与 `labels/` 按文件名（不含扩展名）一一对应。每个标签文件每行一个
目标：

```text
<class_id> <x_center> <y_center> <width> <height>
```

坐标已按图像宽高归一化；`class_id` 从 0 开始（19 类缺陷对应 `0`–`18`）。
一张图可以包含多个目标，不同目标也可以属于不同类别。若某张图缺少标签文件，
转换器会以 `FileNotFoundError` 中止；空标签文件视为无缺陷图像。

`normal/images/{train,val}` 是无缺陷图像，可选但建议提供。它们会被写成全零
mask 和全零 edge，作为 FEDER 的背景样本。

## 2. 第一步：把 YOLO 标签转换为 FEDER 目录

```bat
python -m defect_pipeline.convert --images-dir D:/tyhn/source5_augmented/images --labels-dir D:/tyhn/source5_augmented/labels --normal-images-dir D:/tyhn/source5_augmented/normal/images --out-dir D:/tyhn/fedef_data
```

生成以下目录：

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

`Imgs/` 中的每张图，在 `GT/` 中都有同名 mask，在 `Edge/` 中都有同名边缘图。
每个 YOLO 框会被栅格化为填充矩形；重叠的框会合并到同一张二值 mask 中。
`Edge/` 是该 mask 的形态学梯度。

常用参数：

| 参数 | 作用 |
|---|---|
| `--copy` | 复制图像而不是创建软链接（默认创建软链接） |
| `--ignore-normal` | 不把 `normal/images/...` 加入全零样本 |
| `--normal-images-dir DIR` | 正常图根目录，期望其下有 `train/`、`val/` |
| `--nc 19` | 缺陷类别数（默认 19）；类别 id 超出 `[0, nc)` 会报错 |

说明：

- 默认创建软链接；如果输出文件系统不支持软链接，请使用 `--copy`。
- 图像读写使用内存解码/编码（`cv2.imdecode` / `cv2.imencode`），因此支持中文等
  非 ASCII 文件名，无需重命名数据集。
- 由框生成的 mask 是矩形近似，不是真实缺陷轮廓。它适合作为 FEDER 首轮微调的
  基线，但与 `GT/` 计算的像素级 Dice/IoU 只能衡量与矩形框的重合度。如有
  多边形或像素级标注，可以直接用真实 mask 替换 `GT/`，并按需重新生成
  `Edge/`；FEDER 会直接读取这些 mask。

## 3. 第二步：微调 FEDER 二值分割器

```bat
python Train.py --epoch 160 --lr 1e-4 --batchsize 36 --trainsize 384 --train_root D:/tyhn/fedef_data/train --val_root D:/tyhn/fedef_data/val --save_path D:/tyhn/snapshot/fedef_fabric/ --gpu_id 0
```

`--train_root` 和 `--val_root` 指向上一步生成的分割根目录；脚本会自行拼接
`Imgs/`、`GT/` 和 `Edge/`。`--save_path` 必须以 `/` 结尾，因为脚本直接进行
字符串拼接。训练数据加载器同时接受 `.jpg`、`.jpeg`、`.png` 和 `.bmp` 图像，
中文文件名可以直接使用。

训练过程中会生成：

```text
D:/tyhn/snapshot/fedef_fabric/
├── Net_epoch_best.pth     # 验证 MAE 最低的 checkpoint
├── Net_epoch_<n>.pth      # 定期或每轮保存的 checkpoint
├── log.log
└── summary/               # TensorBoard 事件文件
```

`--gpu_id` 控制 `CUDA_VISIBLE_DEVICES`：`--gpu_id 0` 选择一张物理 GPU，
`--gpu_id 0,1` 选择两张。传给 `DataParallel` 的 `device_ids` 是可见设备编号
（`0` 或 `0,1`），不是物理 GPU 编号。

验证指标是预测 mask 与框 mask 之间的 MAE，适合比较不同训练配置，但不是轮廓
质量指标。`Edge/` 中的是矩形 mask 的形态学梯度，并不是学习得到的真实缺陷
边界；解读边缘损失时需要注意这一点。

## 4. 第三步：训练 19 类目标分类器

```bat
python -m defect_pipeline.train_classifier --train-images D:/tyhn/source5_augmented/images/train --train-labels D:/tyhn/source5_augmented/labels/train --val-images D:/tyhn/source5_augmented/images/val --val-labels D:/tyhn/source5_augmented/labels/val --out D:/tyhn/snapshot/classifier.pth
```

每个 YOLO 框对应一个训练 crop，因此一张图里的多个缺陷会产生多个样本。crop
保持框的宽高比，四周增加少量边距（默认 5%），再 padding 成 224×224 的正方形。
训练增强仅包含水平翻转、±5° 旋转和轻度颜色抖动；标签为该框的 `class_id`。

分类器与 FEDER 相互独立：它在训练时使用真实框裁出的 crop，而在推理时接收
从 FEDER 预测 mask 中裁出的 crop。常用参数：

| 参数 | 作用 |
|---|---|
| `--backbone resnet18` / `resnet50` | 默认 `resnet50`；`resnet18` 更快 |
| `--image-size 224` | 输入尺寸；推理时应保持一致 |
| `--margin 0.05` | 每个 crop 相对框增加的边距比例 |
| `--epochs 100` | 训练轮数 |
| `--no-class-weights` | 关闭按类别频率倒数自动生成的 class weight |
| `--label-smoothing 0.05` | 标签平滑值（设为 0 可关闭） |
| `--device cuda` | 设备覆盖；默认优先 CUDA，否则使用 CPU |

checkpoint 除权重外还保存 `num_classes`、`backbone`、`image_size` 和 `margin`。
`infer.py` 会从中恢复 `num_classes` 与 `backbone`；如果训练时使用了非默认的
`--image-size` 或 `--margin`，推理时也应传入相同值（`--image-size 0` 表示回退到
checkpoint 中保存的尺寸）。class weight 默认根据训练集标签计算，适合处理 19 类
缺陷通常存在的类别不均衡问题。

## 5. 第四步：测试——分割并分类图像

```bat
python -m defect_pipeline.infer --image D:/tyhn/source5_augmented/images/val/example.jpg --fedef-checkpoint D:/tyhn/snapshot/fedef_fabric/Net_epoch_best.pth --classifier D:/tyhn/snapshot/classifier.pth --out-dir D:/tyhn/results
```

脚本先用 FEDER 对图像做前景预测，按 `--threshold`（默认 0.5）二值化，再做
连通域分析、过滤过小的连通域、逐区域裁剪，最后由分类器给出 top-1 类别。
输出文件如下：

```text
D:/tyhn/results/
├── example_components.csv
└── example_labeled.png
```

`example_components.csv` 每行对应一个连通域，字段为
`component, x1, y1, x2, y2, area, class_id, score`。`class_id` 与 YOLO 标注中的
零基类别 id 一致；`score` 是分类器 softmax 得到的概率。`example_labeled.png`
在原图上叠加按类别配色的缺陷区域和边界框。

常用参数：

| 参数 | 作用 |
|---|---|
| `--mask MASK.png` | 跳过 FEDER，直接使用预先计算好的二值 mask |
| `--fedef-checkpoint PATH` | FEDER 权重；除使用 `--mask` 外必需 |
| `--classifier PATH` | 19 类分类器 checkpoint（必需） |
| `--threshold 0.5` | FEDER 前景阈值 |
| `--min-area 20` | 丢弃面积小于该值（像素）的连通域 |
| `--seg-size 384` | FEDER 输入分辨率（与训练时 384 对应） |
| `--image-size 224` | 分类器输入尺寸 |
| `--margin 0.05` | 推理时 crop 的边距比例 |
| `--device cuda` | 设备覆盖 |

当前实现一次只处理一张图；需要批量处理时，可以用 shell 的 `for` 循环逐张调用，
脚本本身没有 batch 推理模式。

## 6. 已知局限

- **相邻缺陷会合并。** 二值 mask 无法区分彼此贴合的不同类别缺陷；连通域
  分析会把它们作为一个区域返回。可以使用 YOLO 框做实例拆分作为后备，但该逻辑
  尚未实现。
- **监督信号是矩形。** 框 mask 描述的是外接矩形而不是轮廓；与 `GT/` 计算的
  Dice/IoU 本质上是框重合度。像素级轮廓质量需要多边形或像素级标注。
- **训练/推理存在域差异。** 分类器在训练时看到的是从真实框裁出的干净 crop，
  推理时看到的是从 FEDER 预测 mask 裁出的 crop。FEDER 的误检也可能成为分类器
  的预测，而分类器从未把背景 crop 作为负样本训练过。
- **正常图只用于分割阶段。** `normal/` 图像被写成全零 mask 用于 FEDER 训练，
  不会进入 19 类分类器的训练集。如果误检仍然较多，可以另行采集困难负样本
  （hard-negative crops）或增加独立的 `normal` 类，而不是把全零 mask 直接当作
  分类器的负样本。
- **边缘图只是近似。** `mask_to_edge` 生成的是矩形 mask 的形态学梯度，不是
  学习得到的轮廓。
