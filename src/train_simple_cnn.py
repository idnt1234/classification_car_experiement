"""
============================================================
汽车分类任务 - 简单CNN从零训练版
============================================================

"""

# ============================================================
# 第1部分：导入库
# ============================================================

import os
import sys
import time
import json
import random
import argparse
from pathlib import Path
from datetime import datetime
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import pandas as pd
from tqdm import tqdm

import multiprocessing
torch.backends.cudnn.benchmark = True


# ============================================================
# 第2部分：日志工具
# ============================================================
# 之前的版本只在控制台打印，关闭终端就看不到历史记录了。
# 这里把所有 print 输出同时保存到日志文件，方便课后复盘。

class Logger:
    """同时输出到终端和文件的日志器"""

    def __init__(self, log_path):
        """
        :param log_path: 日志文件路径
        """
        self.log_path = log_path
        # 'w' = 覆盖写入；想追加可以改成 'a'
        self.f = open(log_path, 'w', encoding='utf-8')

    def print(self, *args, **kwargs):
        """模拟 print：同时输出到终端和文件"""
        msg = ' '.join(str(a) for a in args)
        # 输出到终端
        print(msg, **kwargs)
        # 输出到文件（不带颜色码）
        self.f.write(msg + '\n')
        # 立即刷新，避免崩溃时丢日志
        self.f.flush()

    def close(self):
        """关闭日志文件"""
        self.f.close()


# ============================================================
# 第3部分：配置参数
# ============================================================

class Config:
    """配置类：把所有"会变的参数"集中放在一起"""
    # ---- 数据路径 ----
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    DATA_DIR = str(PROJECT_ROOT / 'data')
    TRAIN_DIR = os.path.join(DATA_DIR, 'train')
    VAL_DIR = os.path.join(DATA_DIR, 'val')
    TRAIN_CSV = os.path.join(DATA_DIR, 'train_labels.csv')
    VAL_CSV = os.path.join(DATA_DIR, 'val_labels.csv')

    # ---- 模型相关 ----
    NUM_CLASSES = 196    # 196种汽车
    MODEL_PATH = str(PROJECT_ROOT / 'best_model_simple.pth')

    # ---- 训练超参数 ----
    BATCH_SIZE = 64         # 一次喂多少张图。CNN从零训练通常用更大的batch
    NUM_EPOCHS = 40         # 从零训练需要更多epoch
    LEARNING_RATE = 0.001   # AdamW 的常用初始学习率
    WEIGHT_DECAY = 1e-4     # 权重衰减（L2正则化），减轻过拟合
    WARMUP_EPOCHS = 3       # 预热 epoch 数
    LABEL_SMOOTHING = 0.1   # 标签平滑：让模型不那么"自信"

    # ---- 设备 ----
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # Windows 下 DataLoader 多进程有时会慢/卡，可以先用 2；如果还慢就改成 0
    NUM_WORKERS = 2
    # 只有真的用 CUDA 时才开 pin_memory
    PIN_MEMORY = torch.cuda.is_available()
    # 是否启用混合精度训练，GPU下建议开
    USE_AMP = torch.cuda.is_available()


cfg = Config()


def parse_args():
    """命令行参数，便于复现实验和进行单变量消融。"""
    parser = argparse.ArgumentParser(description='汽车分类 SimpleCNN 训练/消融实验')
    parser.add_argument('--experiment-name', default='train', help='实验名称')
    parser.add_argument('--lr', type=float, default=cfg.LEARNING_RATE, help='初始学习率')
    parser.add_argument('--batch-size', type=int, default=cfg.BATCH_SIZE, help='batch size')
    parser.add_argument('--weight-decay', type=float, default=cfg.WEIGHT_DECAY, help='AdamW weight decay')
    parser.add_argument('--epochs', type=int, default=cfg.NUM_EPOCHS, help='训练 epoch 数')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--num-workers', type=int, default=0, help='DataLoader worker 数；Windows 受限环境建议 0')
    parser.add_argument('--resume-from', default=cfg.MODEL_PATH, help='所有消融实验共用的初始权重')
    parser.add_argument('--output-dir', default='experiments/results', help='日志、权重和结果保存目录')
    return parser.parse_args()


def set_seed(seed):
    """固定主要随机源，使各组消融尽量可复现。"""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 第4部分：自定义数据集（Dataset）
# ============================================================

class CarDataset(Dataset):
    """
    汽车图片数据集
    PyTorch要求数据集必须实现两个方法：
        __len__()       ：返回总样本数
        __getitem__(idx)：返回第 idx 个样本
    """

    def __init__(self, csv_file, img_dir, transform=None):
        """初始化：保存表格、图片目录、预处理方法"""
        self.df = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        """返回数据集大小"""
        return len(self.df)

    def __getitem__(self, idx):
        """根据索引取出一张图和它的标签"""
        img_name = self.df.iloc[idx]['fname']
        label = self.df.iloc[idx]['label_id']

        img_path = os.path.join(self.img_dir, img_name)
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)


# ============================================================
# 第5部分：图像预处理（Transforms）—— 重点优化点
# ============================================================
# 数据增强（Data Augmentation）是少样本学习的"神器"：
#   通过对图片做随机变换，相当于免费获得"新"的训练样本。
#   比如同一张车，水平翻转一下、变亮一点，都是"新的训练数据"。

# 训练时的预处理：使用强数据增强
train_transform = transforms.Compose([
    # 1) 几何变换：让模型认得不同位置/角度的车
    transforms.Resize((144, 144)),                # 先放大，给随机裁剪留空间
    transforms.RandomCrop(128),                   # 随机裁剪128x128
    transforms.RandomHorizontalFlip(p=0.5),       # 50%水平翻转
    transforms.RandomRotation(15),                # 随机旋转±15度
    # ↑ 让模型认得稍微歪一点的车

    # 2) 颜色变换：让模型不依赖特定颜色
    transforms.ColorJitter(brightness=0.3,        # 亮度±30%
                           contrast=0.3,          # 对比度±30%
                           saturation=0.3,        # 饱和度±30%
                           hue=0.1),              # 色相±10%
    # ↑ 不同光照下拍的车颜色不同，增强后模型更鲁棒

    # 3) 转Tensor + 归一化
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5],     # 归一化到[-1, 1]
                         std=[0.5, 0.5, 0.5]),

    # 4) 随机擦除：随机遮住一小块
    transforms.RandomErasing(p=0.25,                # 25%概率触发
                              scale=(0.02, 0.15)),  # 擦除2%~15%的区域
    # ↑ 强迫模型学习"看部分也能识别"
])

# 验证时的预处理：不做随机增强
val_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5],
                         std=[0.5, 0.5, 0.5])
])


# ============================================================
# 第6部分：搭建CNN模型（核心部分！）
# ============================================================
# v2 改进：加深到 4 个卷积块，每块用 2 个 3x3 卷积（VGG风格）
#   2个3x3卷积的感受野 = 1个5x5卷积，但参数更少、非线性更强
# 同时用 AdaptiveAvgPool 替代最后的展平，让模型对输入尺寸更鲁棒。

class ConvBlock(nn.Module):
    """
    卷积块：Conv -> BN -> ReLU -> Conv -> BN -> ReLU -> Pool
    这是 VGG 网络的经典设计，2 个小卷积代替 1 个大卷积。
    """

    def __init__(self, in_c, out_c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 尺寸减半
        )

    def forward(self, x):
        return self.block(x)


class SimpleCNN(nn.Module):
    """
    改进版 CNN：4个卷积块 + 全局平均池化 + 全连接层

    结构（输入128x128）：
        Block1 (3->64)    -> 64x64
        Block2 (64->128)  -> 32x32
        Block3 (128->256) -> 16x16
        Block4 (256->512) -> 8x8
        AdaptiveAvgPool   -> 1x1
        FC (512 -> 196)
    """

    def __init__(self, num_classes=196, dropout=0.5):
        super().__init__()

        # 4个卷积块，逐步增加通道数（提取更复杂的特征）
        self.block1 = ConvBlock(3, 64)
        self.block2 = ConvBlock(64, 128)
        self.block3 = ConvBlock(128, 256)
        self.block4 = ConvBlock(256, 512)

        # 全局平均池化：把每个通道的特征图压成一个数
        # 不管输入多大，输出都是 [B, 512, 1, 1]
        self.gap = nn.AdaptiveAvgPool2d(1)
        # ↑ 相比 v1 的 128*16*16=32768 大展平，这里只需要 512
        # ↑ 大幅减少FC层参数，防止过拟合

        # 分类头
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(512, num_classes)

        # 权重初始化：让训练更稳定
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        前向传播
        :param x: [B, 3, 128, 128]
        :return: [B, 196]
        """
        x = self.block1(x)  # [B, 64, 64, 64]
        x = self.block2(x)  # [B, 128, 32, 32]
        x = self.block3(x)  # [B, 256, 16, 16]
        x = self.block4(x)  # [B, 512, 8, 8]

        x = self.gap(x)           # [B, 512, 1, 1]
        x = x.flatten(1)          # [B, 512]  等价于 x.view(B, -1)
        x = self.dropout(x)       # 训练时随机丢弃50%神经元
        x = self.fc(x)            # [B, 196]

        return x


def create_model(num_classes):
    """创建模型的工厂函数"""
    return SimpleCNN(num_classes)


# ============================================================
# 第7部分：学习率调度（Warmup + Cosine）
# ============================================================
# 直接用大学习率训练，模型可能"震荡"不收敛。
# 解法：前几个 epoch 用小学习率"预热"，之后用余弦退火逐步降低。
#   形状像这样: lr
#     ^
#     |    /\
#    /|   /  \
#   / |  /    \____________
#     | /
#     +---------------------> epoch
#     0  WARMUP    cosine decay

class WarmupCosineScheduler:
    """
    自定义学习率调度器：先 warmup 上升，再 cosine 下降
    """

    def __init__(self, optimizer, warmup_epochs, total_epochs, base_lr, min_lr=1e-6):
        """
        :param optimizer: 优化器
        :param warmup_epochs: 预热 epoch 数
        :param total_epochs: 总 epoch 数
        :param base_lr: 最大学习率（warmup 之后到达的值）
        :param min_lr: 最小学习率
        """
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.base_lr = base_lr
        self.min_lr = min_lr
        # 记录当前是第几个 epoch（从0开始）
        self.epoch = 0

    def step(self):
        """每个 epoch 结束时调用一次，返回当前学习率"""
        self.epoch += 1
        if self.epoch <= self.warmup_epochs:
            # Warmup 阶段：线性增长
            # epoch=1 -> lr=base/3, epoch=3 -> lr=base
            lr = self.base_lr * self.epoch / self.warmup_epochs
        else:
            # Cosine 退火阶段：余弦曲线下降
            import math
            progress = (self.epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            # 限制在 [0, 1]
            progress = min(max(progress, 0.0), 1.0)
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))

        # 把算好的学习率应用到优化器
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        return lr


# ============================================================
# 第8部分：训练一个epoch
# ============================================================
# 训练的核心循环（每个batch）：
#   1) 取一批图片
#   2) 模型预测（前向传播）
#   3) 计算预测和真实答案的差距（loss）
#   4) 反向传播，算出每个参数该怎么调整
#   5) 优化器按算出的方向更新参数
# 关键优化：加了梯度裁剪，防止训练不稳定

def train_epoch(model, dataloader, criterion, optimizer, device, log, scaler=None):
    """
    训练一个完整的epoch
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    use_amp = scaler is not None
    pbar = tqdm(dataloader, desc='  Training', file=sys.stdout)
    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast('cuda'):
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        pbar.set_postfix({
            'loss': f'{loss.item():.3f}',
            'acc': f'{100. * correct / total:.2f}%'
        })
    avg_loss = total_loss / total
    avg_acc = 100. * correct / total
    return avg_loss, avg_acc


# ============================================================
# 第9部分：验证函数
# ============================================================
# 验证时只看不学：
#   - model.eval()：关闭dropout
#   - torch.no_grad()：不计算梯度（省内存）

def validate(model, dataloader, criterion, device, log):
    """
    在验证集上评估模型
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        pbar = tqdm(dataloader, desc='  Validating', file=sys.stdout)
        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if device.type == 'cuda':
                with torch.amp.autocast('cuda'):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            pbar.set_postfix({
                'loss': f'{loss.item():.3f}',
                'acc': f'{100. * correct / total:.2f}%'
            })
    avg_loss = total_loss / total
    avg_acc = 100. * correct / total
    return avg_loss, avg_acc


# ============================================================
# 第10部分：主函数
# ============================================================

def main(args):
    """主训练流程"""
    set_seed(args.seed)
    cfg.LEARNING_RATE = args.lr
    cfg.BATCH_SIZE = args.batch_size
    cfg.WEIGHT_DECAY = args.weight_decay
    cfg.NUM_EPOCHS = args.epochs
    cfg.NUM_WORKERS = args.num_workers

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / f'{args.experiment_name}.log'
    model_path = output_dir / f'{args.experiment_name}_best.pth'
    result_path = output_dir / f'{args.experiment_name}_result.json'

    # 创建日志器
    log = Logger(log_path)

    log.print("=" * 70)
    log.print("汽车分类训练 ")
    log.print("=" * 70)

    log.print(f"使用设备: {cfg.DEVICE}")
    log.print(f"torch版本: {torch.__version__}")
    log.print(f"torch CUDA版本: {torch.version.cuda}")
    log.print(f"CUDA是否可用: {torch.cuda.is_available()}")
    if cfg.DEVICE.type == 'cuda':
        log.print(f"GPU型号: {torch.cuda.get_device_name(0)}")
        log.print(f"AMP混合精度: 开启")
    else:
        log.print("当前没有使用GPU，训练会很慢")

    log.print(f"开始时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log.print("=" * 70)

    # ---------- 步骤1：准备数据 ----------
    log.print("\n[1/5] 准备数据...")
    train_dataset = CarDataset(cfg.TRAIN_CSV, cfg.TRAIN_DIR, train_transform)
    val_dataset = CarDataset(cfg.VAL_CSV, cfg.VAL_DIR, val_transform)
    loader_kwargs = {
        'batch_size': cfg.BATCH_SIZE,
        'num_workers': cfg.NUM_WORKERS,
        'pin_memory': cfg.PIN_MEMORY,
    }
    if cfg.NUM_WORKERS > 0:
        loader_kwargs['persistent_workers'] = True
        loader_kwargs['prefetch_factor'] = 2
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        **loader_kwargs
    )
    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        **loader_kwargs
    )

    log.print(f"  训练集: {len(train_dataset)} 张")
    log.print(f"  验证集: {len(val_dataset)} 张")
    log.print(f"  每批: {cfg.BATCH_SIZE} 张")
    log.print(f"  类别数: {cfg.NUM_CLASSES}")
    log.print(f"  每类平均样本: {len(train_dataset) / cfg.NUM_CLASSES:.1f}")

    # ---------- 步骤2：创建模型 ----------
    log.print("\n[2/5] 创建模型...")
    model = create_model(cfg.NUM_CLASSES).to(cfg.DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    log.print(f"  总参数量: {total_params:,}")

    # ---------- 步骤3：恢复训练（如果已有模型）----------
    log.print("\n[3/5] 准备训练...")
    best_acc = 0.0
    initial_acc = None

    if args.resume_from and os.path.exists(args.resume_from):
        try:
            model.load_state_dict(torch.load(args.resume_from, map_location=cfg.DEVICE, weights_only=True))
            log.print(f"  ✓ 已加载 {args.resume_from}，继续训练")
            _, current_acc = validate(model, val_loader, nn.CrossEntropyLoss(), cfg.DEVICE, log)
            initial_acc = current_acc
            log.print(f"  当前模型验证准确率: {current_acc:.2f}%")
        except Exception as e:
            log.print(f"  ! 加载已有模型失败 ({e})，将从头开始训练")

    # ---------- 步骤4：配置损失和优化器 ----------
    # CrossEntropyLoss(label_smoothing=...)：标签平滑
    #   把硬标签 [0,0,1,0,...] 变成 [ε/K, ε/K, 1-ε+ε/K, ε/K, ...]
    #   让模型不那么"自信"，提高泛化能力
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.LABEL_SMOOTHING)

    # AdamW：Adam + 正确的权重衰减实现，比 Adam 更稳定
    optimizer = optim.AdamW(model.parameters(),
                            lr=cfg.LEARNING_RATE,
                            weight_decay=cfg.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler('cuda') if cfg.USE_AMP else None

    # 自定义学习率调度：warmup + cosine
    scheduler = WarmupCosineScheduler(
        optimizer,
        warmup_epochs=cfg.WARMUP_EPOCHS,
        total_epochs=cfg.NUM_EPOCHS,
        base_lr=cfg.LEARNING_RATE
    )

    log.print(f"  损失函数: CrossEntropyLoss (label_smoothing={cfg.LABEL_SMOOTHING})")
    log.print(f"  优化器: AdamW (lr={cfg.LEARNING_RATE}, weight_decay={cfg.WEIGHT_DECAY})")
    log.print(f"  调度器: Warmup({cfg.WARMUP_EPOCHS}) + CosineAnnealing")

    # ---------- 步骤5：训练循环 ----------
    log.print(f"\n[4/5] 开始训练 {cfg.NUM_EPOCHS} 个epoch...")
    log.print("=" * 70)

    start_time = time.time()

    history = []
    final_train_loss = final_train_acc = final_val_loss = final_val_acc = None
    for epoch in range(cfg.NUM_EPOCHS):
        epoch_start = time.time()
        log.print(f"\nEpoch [{epoch+1}/{cfg.NUM_EPOCHS}]")
        log.print("-" * 70)

        # 训练
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, cfg.DEVICE, log, scaler
        )

        # 验证
        val_loss, val_acc = validate(
            model, val_loader, criterion, cfg.DEVICE, log
        )

        # 更新学习率（先 step 拿到本 epoch 的 lr，用于打印）
        current_lr = scheduler.step()

        epoch_time = time.time() - epoch_start

        # 打印本轮结果（同时写日志）
        log.print(f"  训练  - 损失: {train_loss:.4f}, 准确率: {train_acc:.2f}%")
        log.print(f"  验证  - 损失: {val_loss:.4f}, 准确率: {val_acc:.2f}%")
        log.print(f"  当前学习率: {current_lr:.6f}")
        log.print(f"  本轮耗时: {epoch_time:.1f}s")
        history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'lr_after_epoch': current_lr,
            'seconds': epoch_time,
        })
        final_train_loss, final_train_acc = train_loss, train_acc
        final_val_loss, final_val_acc = val_loss, val_acc

        # 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), model_path)
            log.print(f"  ★ 新最佳模型已保存！准确率: {best_acc:.2f}%")

    # ---------- 训练结束 ----------
    total_time = time.time() - start_time
    log.print("\n" + "=" * 70)
    log.print(f"[5/5] 训练完成！")
    log.print(f"  最佳验证准确率: {best_acc:.2f}%")
    log.print(f"  总耗时: {total_time/60:.1f} 分钟")
    log.print(f"  结束时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log.print(f"  模型已保存到: {model_path}")
    log.print("=" * 70)

    result = {
        'experiment_name': args.experiment_name,
        'finished_at': datetime.now().isoformat(timespec='seconds'),
        'lr': cfg.LEARNING_RATE,
        'batch_size': cfg.BATCH_SIZE,
        'weight_decay': cfg.WEIGHT_DECAY,
        'epochs': cfg.NUM_EPOCHS,
        'seed': args.seed,
        'num_workers': cfg.NUM_WORKERS,
        'resume_from': str(args.resume_from),
        'initial_val_acc': initial_acc,
        'final_train_loss': final_train_loss,
        'final_train_acc': final_train_acc,
        'final_val_loss': final_val_loss,
        'final_val_acc': final_val_acc,
        'best_val_acc': best_acc,
        'total_seconds': total_time,
        'log_path': str(log_path),
        'model_path': str(model_path),
        'history': history,
    }
    with open(result_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    log.print(f"  实验结果已保存到: {result_path}")

    log.close()


# ============================================================
# 程序入口
# ============================================================

if __name__ == '__main__':
    multiprocessing.freeze_support()
    main(parse_args())
