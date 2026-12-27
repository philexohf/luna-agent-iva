# 双人标注图像实验

这些命令在仓库根目录执行。脚本读取两份独立的多边形标注，用于检查分歧、按组划分数据并验证分类、检测和分割流程。工作台不依赖这些脚本。

## 用合成数据跑通审计

~~~sh
python -m pip install -e ".[vision]"
python scripts/make_demo.py datasets/demo
python scripts/vision_review.py datasets/demo outputs/review
~~~

生成器只写入空目录，固定随机种子，生成两个 ZIP、60 组共 240 张图片。查看 `outputs/review/summary.json` 和 `queue.json`，应有两条刻意构造的分歧。追加 `--review` 可在有图形界面的机器上逐项复核。合成图片仅用于验证代码。

## 换用自己的数据

复制 [dataset.example.json](dataset.example.json) 到数据根目录并命名为 `dataset.json`。也可将配置保存在仓库内的 `scripts/dataset.local.json`，通过环境变量指定。设置后会优先于数据目录中的配置，包括运行示例时。

~~~powershell
$env:LUNA_DATASET_PROFILE = (Resolve-Path scripts/dataset.local.json).Path
python scripts/vision_review.py datasets/custom outputs/custom-review
Remove-Item Env:LUNA_DATASET_PROFILE
~~~

在 Linux 或 macOS 上可用 `LUNA_DATASET_PROFILE=scripts/dataset.local.json python scripts/vision_review.py datasets/custom outputs/custom-review`。真实数据、映射和结果请保存在仓库外，或使用已忽略的 `datasets/`、`*.local.json` 和 `outputs/`。不要提交原图、标注、权重或密钥。

| 配置项 | 约定 |
| --- | --- |
| `archives` | 相对数据根目录的 ZIP 匹配式，如 `*.zip`。每个文件视为一个批次。 |
| `image_dir`、`annotation_dir`、`annotators` | 图片目录名、标注目录名和两个标注来源名。两份 JSON 都需存在。 |
| `tasks`、`review_tasks` | 训练类别及审计类别。审计默认沿用训练类别。 |
| `aliases`、`cross_pair` | 原标签到标准类别的映射，以及可选的两个易混淆审计类别。不需要时删除 `cross_pair`。 |
| `group_mode` | `folder` 使用图片的直接父目录名，`first_token` 取目录名第一个空白分隔字段。同一对象跨批次应使用同一个组名。 |
| `allow_empty` | 默认关闭。仅当空标注确实表示无目标时开启。 |

例如 ZIP 中的 `images/group01/item.png` 对应 `annotations/reviewer_a/group01/item.png.json` 与 `annotations/reviewer_b/group01/item.png.json`。三个路径可有相同的上层目录。标注需与图片尺寸一致，使用未旋转的像素坐标。

~~~json
{
  "width": 96, "height": 96, "valid": true, "rotate": 0,
  "step_1": {"result": [{
    "valid": true, "attribute": "scratch",
    "pointList": [{"x": 8, "y": 10}, {"x": 16, "y": 10}, {"x": 16, "y": 32}]
  }]}
}
~~~

## 训练与复核

按[环境设置](../README.md)准备设备和权重。分类基线还需要 torchvision 的 ResNet18 和 MobileNet V3 Large 的 `IMAGENET1K_V1` 权重，文件名分别为 `resnet18-f37072fd.pth` 和 `mobilenet_v3_large-8738ca79.pth`。仅做审计无需权重。

~~~sh
python -m pip install -e ".[training]"
python scripts/vision_baseline.py datasets/demo outputs/base
python scripts/vision_finetune.py datasets/demo outputs/base outputs/tune
python scripts/vision_recheck.py datasets/demo outputs/base outputs/tune
~~~

分类按类别排除双方结论不一致的样本。按组约 70% / 15% / 15% 划分，各集合每类至少需要 5 个正例和 5 个负例。后续命令使用相同的数据、类别顺序和划分。修改配置或数据后请换新输出目录并重新运行基线。

~~~sh
python -m pip install -e ".[training,yolo]"
python scripts/vision_training.py datasets/demo outputs/training outputs/tune/metrics.json --smoke
python scripts/vision_detect.py datasets/demo outputs/detect outputs/tune/metrics.json
python scripts/vision_detect.py datasets/demo outputs/segment outputs/tune/metrics.json --transfer outputs/detect/detector.pt --epochs 12
~~~

`--smoke` 以首个类别验证训练、注册、重载和推理，训练、验证、测试集分别要求正负例各至少 48、12、12 张。独立定位实验使用第一份标注训练，分别用两份标注评分。只加载自己生成或来源可信的权重。
