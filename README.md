# 汽车图像分类实验

本项目使用 PyTorch 实现 SimpleCNN，对 196 类汽车图像进行分类，并包含学习率、batch size 和 weight decay 的消融实验。

## 项目结构

```text
.
├── README.md
├── requirements.txt
├── experiment_record.md
├── experiement_record.xlsx
├── .gitignore
├── data/                       # 数据集，不提交 Git
├── experiments/
│   └── results/                # 日志、JSON 和模型权重，不提交 Git
└── src/
    └── train_simple_cnn.py
```

## 环境安装

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

如需使用 NVIDIA GPU，请根据本机 CUDA 环境从 PyTorch 官网安装对应版本的 `torch` 和 `torchvision`。

## 数据目录

训练集与验证集放在 `data/` 下：

```text
data/
├── train/
├── val/
├── train_labels.csv
└── val_labels.csv
```

CSV 至少包含 `fname` 和 `label_id` 两列。

## 运行训练

```powershell
python src/train_simple_cnn.py --experiment-name baseline --epochs 40
```

示例：运行 5 个 epoch 的学习率消融实验：

```powershell
python src/train_simple_cnn.py --experiment-name ablation_lr_5e --lr 0.0005 --batch-size 64 --weight-decay 0.0001 --epochs 5
```

训练日志、最佳权重和逐 epoch JSON 默认保存到 `experiments/results/`。

## 实验结果

结果汇总见 [experiment_record.md](experiment_record.md) 和 `experiement_record.xlsx`。
