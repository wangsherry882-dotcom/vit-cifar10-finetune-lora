# ViT-B/16 CIFAR-10 微调与 LoRA 对比实验

本仓库整理两份实验报告对应的代码、正式运行记录、图表和报告。模型使用 TorchVision IMAGENET1K_V1 预训练权重。

## 实验与数据对应

| 实验 | 运行目录（runs/ 下） | 最佳验证准确率 | 最佳轮次 | 测试准确率 |
|---|---|---|---|---|
| 独立全参数微调 | cifar10_vitb16_amp | 97.44% | 8 | 97.40% |
| LoRA 对比：Full FT 基线 | cifar10_fullft_timing | 97.48% | 6 | 96.83% |
| LoRA Q+V，lr=3e-5 | cifar10_lora_r8 | 96.94% | 8 | 96.85% |
| LoRA Q+V，lr=1e-4 | cifar10_lora_r8_lr1e4 | 97.34% | 7 | 97.47% |

两次 Full FT 是不同运行；LoRA 对比采用 cifar10_fullft_timing，不能用独立微调的 97.40% 替换。
共同设置：10 epochs、batch size 64、seed 42、AdamW、weight decay 0.01、AMP、224×224 输入；训练/验证/测试为 45000/5000/10000。LoRA 为 Q/V 投影、r=8、alpha=16、dropout=0.1，并训练分类头。

## 文件说明

- train_cifar10.py：归档的全参数微调训练脚本。
- train_cifar10_lora.py：归档的 Q+V LoRA 训练脚本。
- plot_curves.py：读取 runs/cifar10_vitb16_amp 的日志绘制独立微调曲线。
- runs/：四次正式运行的原始 CSV、测试结果，以及存在的配置和图片。
- figures/：从两份报告中直接提取的内嵌图片，保留报告原图；文件顺序不保证对应图号。
- reports/：两份 Word 原始报告。
- experiment_summary.csv：从原记录核对的指标索引。
- file_manifest.json：复制文件的来源、整理后 SHA-256 及改动说明。

不包含 CIFAR-100、FFN 消融、smoke/试运行、数据集、模型权重。

## 运行说明

从仓库根目录运行。依赖见 requirements.txt；没有保存原环境版本锁定，归档脚本也不能证明就是当时每次运行的精确版本，未重新训练验证。报告数值以保留的原始运行记录为依据；重新运行可能因环境和非确定性产生差异。

为便于迁移，两个训练脚本的原硬编码数据路径 /root/resnet_cifar10/data 已在复制版本中改为相对目录 data；其他训练代码保持不变。首次运行会按原脚本下载 CIFAR-10 和预训练权重，需要网络。

以下命令使用新的输出目录，避免覆盖历史结果：

```bash
python train_cifar10.py --epochs 10 --batch-size 64 --lr 3e-5 --seed 42 --out runs/new_fullft
python train_cifar10_lora.py --epochs 10 --batch-size 64 --lr 3e-5 --seed 42 --lora-r 8 --lora-alpha 16 --lora-dropout 0.1 --out runs/new_lora_lr3e5
python train_cifar10_lora.py --epochs 10 --batch-size 64 --lr 1e-4 --seed 42 --lora-r 8 --lora-alpha 16 --lora-dropout 0.1 --out runs/new_lora_lr1e4
```

全参数微调脚本也用于 Full FT 对比基线；具体历史耗时与显存见 runs/cifar10_fullft_timing/test_result.txt。原始实验目录未修改，权重仍保留在原位置。
