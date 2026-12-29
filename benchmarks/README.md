# 工业视觉离线评测

第一版回答一个问题：露娜根据误判提出的参数调整，在未参与调参的图片上还能减少错误吗？

按[项目安装说明](../README.md#快速开始)安装依赖后，在仓库根目录执行。默认仅打印结果，`--output` 创建新的 JSON 文件，已有文件不会被覆盖。

```bash
python -m benchmarks
python -m benchmarks --case glare
python -m benchmarks --output outputs/baseline.json
python -m benchmarks --manifest datasets/inspection/samples.json --output outputs/inspection.json
```

每个场景创建独立临时项目，退出时清理。程序调用内置 `builtin-anomaly-v1`、四角色规则评审和参数实验服务，不启动服务器，不使用大模型。所有方案变更只发生在临时项目中。

## 如何读结果

- **tune FP/FN** 是调参集的误检数和漏检数，箭头左侧为默认参数，右侧为最终参数。诊断模块从调参集生成候选，实验服务选择两类错误均未增加且至少一项减少的候选。没有合适候选时保留默认参数。
- **test FP/FN** 是独立测试集上的同一组比较。参数选定后才计算这组指标，结果不反馈给选参流程。`test.regressed` 表示任意一类错误增加。即使两版总错误数相同，也会检查两类错误各自的变化。
- **candidates** 统计实际试跑的候选数，不含基线。`workflow.trials` 记录实验各组参数差异和错误数。符合复用条件的方案会在同一项目的新方案中复验一次历史经验。`experience_replay.reproduced` 只表示同一调参集上的参数和错误数可复现，跨批次效果仍需验证。
- **gate** 表示最终方案在调参集上的质量门禁。`review` 记录调参前的规则评审、首条建议与诊断候选。评审结果用于观察，程序按固定流程调用工具，未测量语言模型的自主决策能力。

JSON 同时记录数据指纹、模型哈希、基线参数、混淆矩阵计数、准确率、精确率、召回率及误检率和漏检率。NG 为正类，分母为零时比率为 `null`。`delta_fp` 和 `delta_fn` 是新计数减旧计数。命令成功表示评测执行完成，质量退化也会生成报告。

## 合成场景

样例使用 64 × 64 灰度底图和矩形区域，改变亮度、位置、模糊程度及类别比例。每个独立测试集只有两张 OK 和两张 NG。以下是内置检测器的回归预期，不能用于估计产线准确率。

| 场景 | 测试重点 | 独立测试集 FP/FN 变化 |
| --- | --- | --- |
| clean | 无错误时保留原参数 | 0/0 → 0/0 |
| glare | 亮斑导致误检 | 1/0 → 0/0 |
| faint_defect | 暗区未达到检出阈值 | 0/1 → 0/0 |
| shift | 亮斑与真实亮缺陷发生混淆 | 1/0 → 0/1 |
| only_ok | 调参集缺 NG，跳过实验并阻止门禁通过 | 0/0 → 0/0 |
| overexposed | 背景过亮 | 2/0 → 0/0 |
| underexposed | 背景过暗 | 2/0 → 0/0 |
| blur | 高斯模糊，仍有漏检，门禁未通过 | 0/2 → 0/1 |
| imbalanced | 调参集两张 OK、八张 NG | 0/1 → 0/0 |

## 接入自己的图片

在清单所在目录准备图片。一个工件的多帧图片、同批次的相关样本使用同一个 `group`。若验证目标是跨批次泛化，就按批次分组。

```json
{
  "samples": [
    {"file":"a/ok.png", "label":"OK", "split":"tune", "group":"batch-a"},
    {"file":"a/ng.png", "label":"NG", "split":"tune", "group":"batch-a"},
    {"file":"b/ok.png", "label":"OK", "split":"test", "group":"batch-b"},
    {"file":"b/ng.png", "label":"NG", "split":"test", "group":"batch-b"}
  ]
}
```

每组最多 500 张。调参集至少一张，正式调参需要两类标签。独立测试集必须包含两类。程序拒绝目录外路径、跨组工件、解码为相同 RGB 像素的重复图片以及非法标签。压缩、裁剪后的近重复图仍需通过分组隔离。清单标签作为真值，人工标注是否正确仍需复核。

建议把本地清单和原图放在仓库根目录已忽略的 `datasets/`，报告放在 `outputs/`。报告不包含原图、源文件名或组名。比较多次实验时固定清单顺序、代码版本和运行环境，并核对 `dataset_hash` 和 `model_hash`。
