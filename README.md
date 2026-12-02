# CIFAR-10 图像分类：基础 CNN 与残差 SE 网络

本仓库用于当代人工智能作业三。项目使用 PyTorch 完成 CIFAR-10 的训练、验证和测试，并比较基础 CNN 与加入残差连接、SE 通道注意力的改进模型。实验还使用数据增强、标签平滑、余弦退火学习率和早停，最后输出混淆矩阵、误分类样本与 Grad-CAM 图。

## 文件说明

```text
cifar10-image-classification/
├── train.py              # 数据加载、训练、验证、早停和模型保存
├── models.py             # 基础 CNN、残差块、SE 模块和改进网络
├── evaluate.py           # 测试、可视化和可解释性分析
├── requirements.txt
├── results/              # 训练记录、指标和实验图
└── checkpoints/          # 本地生成，已忽略，不上传 GitHub
```

## 实验设置

- 原始训练集按固定随机种子 42 划分为 45,000 张训练图像和 5,000 张验证图像。
- 10,000 张测试图像不参与训练或调参，只在加载最佳模型后评估。
- 基础模型使用归一化图像；改进模型增加随机裁剪、水平翻转和 RandAugment。
- 两个模型均使用 SGD、Nesterov 动量和余弦退火学习率；改进模型增加 0.1 标签平滑。
- 最多训练 50 轮，验证准确率连续 12 轮没有提升时停止，并保存验证准确率最高的模型。

## 环境配置

推荐 Python 3.12。普通依赖可以直接安装：

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

如果使用 NVIDIA 显卡，建议按 PyTorch 官网说明安装与本机 CUDA 匹配的版本。本实验采用 PyTorch 2.9.1、torchvision 0.24.1 和 CUDA 12.8 构建，可用以下命令安装：

```bash
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install numpy matplotlib
```

## 运行顺序

在项目根目录依次执行：

```bash
python train.py --model baseline --epochs 50
python train.py --model improved --epochs 50
python evaluate.py --model all
```

首次运行会自动下载 CIFAR-10。默认使用主进程加载数据，避免 Windows 多进程重复加载 CUDA DLL 导致页面文件不足；Linux 或内存充足时可通过 `--num-workers 4` 加速。显卡内存不足时，可将训练命令的批大小调小，例如 `--batch-size 128`。

只评估改进模型：

```bash
python evaluate.py --model improved
```

## 输出文件

- `results/baseline_history.json`、`results/improved_history.json`：每轮训练与验证指标。
- `results/*_curves.png`：两个模型各自的 loss 和 accuracy 曲线。
- `results/model_comparison.png`：验证集指标对比。
- `results/*_test_metrics.json`：测试集总体准确率、每类准确率和混淆矩阵数值。
- `results/metrics.json`：两个模型的汇总结果及准确率提升。
- `results/*_confusion_matrix.png`：测试集混淆矩阵。
- `results/*_per_class_accuracy.png`：每类测试准确率。
- `results/improved_misclassified.png`：高置信度误分类样本。
- `results/improved_gradcam.png`：改进模型的 Grad-CAM 可视化。

模型权重保存在 `checkpoints/`，数据集保存在 `data/`，二者均在 `.gitignore` 中排除。运行训练命令即可重新生成权重。

## 实验结果

以下结果来自本次实际训练，测试时加载验证准确率最高的权重：

| 模型 | 最佳轮次 | 最佳验证准确率 | 测试 Loss | 测试准确率 | 训练用时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 基础 CNN | 32 | 78.52% | 1.1184 | 77.45% | 9.6 min |
| 残差 SE 网络 | 46 | 93.80% | 0.2805 | 93.42% | 33.0 min |

改进模型的测试准确率比基础 CNN 高 **15.97 个百分点**。逐类准确率、混淆矩阵和训练曲线见 `results/`，汇总数值见 `results/metrics.json`。由于不同显卡和 CUDA 版本的浮点计算存在差异，完全重新训练时小数位可能略有变化，但数据划分、模型和训练参数保持一致。
