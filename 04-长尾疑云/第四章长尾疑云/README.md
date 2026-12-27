# 第四章 长尾图像分类代码

`train_resnet18.py` 根据本对话中提供的原始 ResNet-18 训练脚本重建；不是从服务器复制的原文件，因此再次运行的结果可能不同。已记录运行结果：随机初始化 OOF Macro-F1 0.40733，ImageNet 预训练 OOF Macro-F1 0.63516。两者训练轮数不同，不能将差异完全归因于预训练。

将竞赛数据解压到 `data/`，其中包含 `train/`、`test/`、`train.csv` 和 `sample_submission.csv`。安装 Python 依赖 torch、torchvision、numpy、pandas、pillow、scipy、scikit-learn。

```bash
python train_resnet18.py --data data --output run_strict --folds 5 --epochs 80 --batch-size 64
python train_resnet18.py --data data --output run_pretrained --folds 5 --epochs 20 --batch-size 64 --pretrained
```

预训练版本首次运行可能下载 ImageNet 权重。仅在规则允许时使用。测试集输出 `submission.csv` 使用题目给出的类别比例配额；`submission_raw.csv` 不使用配额。OOF 分数是训练集交叉验证分数，不能视为官方测试分数。训练过程不保存模型权重，具体软件版本和 GPU 型号请以实际运行环境为准。

另外两个架构的实验也根据对话重建，均依赖同目录下的 `train_resnet18.py`：

```bash
# 版本三：随机初始化 WideResNet-28-2，曾记录 OOF 0.33884
python train_wrn28_2.py --data data --output run_wrn28_2 --folds 5 --epochs 250 --top-k 3 --batch-size 64

# 版本四：ImageNet 预训练 EfficientNet-B0，曾记录 OOF 0.55331
python train_efficientnet_b0.py --data data --output v2_efficientnet --folds 5 --epochs 18 --warmup 3 --top-k 3 --batch-size 64
```

上述三个脚本是根据对话中的方案重建，不是服务器原始文件。本地仅做语法检查，未在服务器重跑；原始日志数值并非新脚本的验证结果，重新运行可能不同。
