# 实验记录

所有消融实验均从同一份 baseline 权重开始训练，随机种子为 42，训练 5 个 epoch。T1-acc 表示实验期间的最佳验证准确率。

| 实验 | lr | batch size | weight decay | Epoch | T1-acc | 说明 |
|---|---:|---:|---:|---:|---:|---|
| baseline | 0.001 | 64 | 0.0001 | 36 | 41.39% | 40 轮训练中的最佳结果 |
| lr-ablation | 0.0005 | 64 | 0.0001 | 5 | 41.73% | 仅调整学习率 |
| bs-ablation | 0.001 | 32 | 0.0001 | 5 | 39.47% | 仅调整 batch size |
| wd-ablation | 0.001 | 64 | 0.001 | 5 | 35.98% | 仅调整 weight decay |

详细日志、模型权重及逐 epoch 指标位于 `experiments/results/`。
