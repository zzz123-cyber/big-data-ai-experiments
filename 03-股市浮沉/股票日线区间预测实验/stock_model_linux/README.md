# 股票日线区间预测：Linux 运行说明

任务依据：《股市风云.pptx》两页要求。前9日预测第10日最低价与最高价，输出231条测试预测。Xshell用于连接Linux服务器，Python程序实际在服务器执行。

## 1. 模型设计

采用“候选模型比较 + 自适应波动尺度 + 独立区间校准”。不预设复杂模型一定胜出，442个样本尤其需要控制过拟合。

- 中点候选：第9日收盘价、岭回归、浅层CatBoost，以及岭回归/CatBoost与收盘价的25%/75%组合。
- CatBoost中点模型：深度3、400棵树、学习率0.025、L2正则30、MAE损失。目标为相对第9日收盘价的中点变化率。
- 宽度候选：9日平均振幅、3日平均振幅、指数加权振幅、CatBoost预测的条件半径，以及条件半径与平均振幅的组合。
- CatBoost半径模型：80%分位数损失，预测真实区间两端距第9日收盘价的最大距离。这个80%是内部尺度学习参数，最终覆盖目标仍为95%。
- 预测校准：独立校准集上的 `r=max(center-low, high-center)/scale`，取有限样本修正的95%分位数q。最终区间为 `[max(0,center-q*scale),center+q*scale]`。
- 开发集先用4折折外预测比较候选。复杂模型预估提升不足1%时，采用“收盘价+9日平均振幅”基线。

特征包括9日OHLC的相对价格、日振幅、实体、收盘位置、3/5/9日趋势和波动、最近跳空等。所有价格除以本样本第9日收盘价，避免匿名样本的独立缩放干扰。ID和目标列不作为输入；不根据打乱后的行号构造时间序列。

## 2. 验证设计

默认外层5折：每次留出约20%的样本，剩余样本再划分开发集80%和校准集20%。模型选择只使用开发集。选型后在开发集拟合，再用独立校准集确定q，最后预测外层留出样本。

`metrics.json`里的`nested_cv`汇总442个外层留出预测，`baseline_same_splits`是完全相同划分下的简单基线。它们才适合公平比较。`development_comparison.csv`包含选型成绩，使用了开发集折外残差选宽度，不能当作独立验证成绩。

最终模型另用全部训练数据的80%开发集选型和训练，20%独立校准集校准。校准样本不再用于模型拟合。95%为交换性假设下的边际覆盖目标，不保证每个样本覆盖，也不保证每个小验证折或未知测试集通过90%门槛。日期和股票标识缺失，无法验证跨时期、跨股票泛化。

此交叉验证用于内部评估，数据已用于前一版本实验，不是新的外部盲测数据。最终模型与各外层折的具体选择可能不同，汇总成绩描述训练流程，不等同于最终模型未知测试集成绩。

## 3. 上传与环境

建议Linux x86_64服务器，Python 3.11或3.12，普通CPU。无需CUDA。可使用Xftp或已有SFTP工具把整个stock_model_linux文件夹上传到服务器，例如`~/stock_model_linux`。

目录应为：

```text
stock_model_linux/
  train.py
  predict.py
  requirements.txt
  run.sh
  README.md
  data/
    train.csv
    test.csv
    sample_submission.csv
    metadata.json
```

Xshell连接服务器后执行：

```bash
cd ~/stock_model_linux
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

上面假设python3已经是3.11或3.12。如系统python3版本不同，但已安装python3.11，则创建环境时改用`python3.11 -m venv .venv`。如果使用已有Conda，可执行`conda create -n stockrange python=3.11 -y`及`conda activate stockrange`替代venv两行。不要在系统Python中直接混装依赖。

## 4. 运行完整训练和验证

```bash
python -u train.py --data-dir data --output-dir outputs --threads 4
```

每完成一个外层折会打印实际指标。也可用`bash run.sh`运行。预计耗时随服务器变化，以日志进度为准。

如果需要断开Xshell仍继续运行，在已激活虚拟环境后执行：

```bash
nohup python -u train.py --data-dir data --output-dir outputs --threads 4 > train.log 2>&1 &
tail -f train.log
```

`Ctrl+C`退出日志查看，不会终止nohup后台训练。不要同时启动多份训练写入同一个outputs目录。

可选：只执行最终模型选型、校准和预测，省略外层验证：

```bash
python -u train.py --data-dir data --output-dir outputs_fast --threads 4 --skip-cv
```

首次运行建议保留完整验证。`--coverage`默认0.95；提高它通常加宽区间，可能降低宽度得分，不能依据测试集未知结果判断是否更优。代码不反复搜索随机种子或外层验证结果。

## 5. 结果文件

| 文件 | 用途 |
|---|---|
| outputs/sample_submission.csv | 最终需要提交的文件，包含sample_id、pred_low、pred_high |
| outputs/metrics.json | 外层汇总指标、同划分基线、最终模型选择及数据哈希 |
| outputs/fold_metrics.csv | 各外层折的性能，关注低于90%覆盖率的折 |
| outputs/oof_predictions.csv | 每个训练样本的外层留出预测 |
| outputs/development_comparison.csv | 最终开发集候选比较，仅用于选型 |
| outputs/final_split.csv | 最终开发/校准划分，便于复核 |
| outputs/model.joblib | 保存的模型，用于同环境再次预测 |

查看结果：

```bash
cat outputs/metrics.json
head outputs/sample_submission.csv
wc -l outputs/sample_submission.csv
```

本数据应有232行，包含1行表头和231行预测。用Xftp下载`outputs/sample_submission.csv`提交，`data/sample_submission.csv`仍为原始空模板。

再次使用保存模型：

```bash
python predict.py --model outputs/model.joblib --test data/test.csv --output outputs/prediction_again.csv
```

仅加载自己训练产生的joblib文件。模型文件包含Python对象，需保持源码与依赖版本一致，推荐直接在服务器训练，而非依赖跨平台复制二进制模型。

## 6. 评分含义

MAE和MAPE计算预测区间中点与真实中点的误差。PICP要求预测下界≤真实最低价且预测上界≥真实最高价。WSMAPE比较预测与真实宽度。

综合分严格按PPT：PICP<90%时为0；否则以MAE、MAPE、覆盖率、WSMAPE按0.35/0.15/0.35/0.15的指数加权，覆盖率奖励在95%封顶。教师参考常数为1.104245、1.127963%、39.065748%，不能用本地验证指标替换。

## 7. 常见问题

- 找不到CSV：在项目目录运行，或给`--data-dir`传绝对路径。
- 提示Python版本不满足：使用3.11/3.12创建新环境，再安装依赖。
- CatBoost安装失败：先确认64位Linux和受支持的Python版本，并查看pip的具体错误。
- 进程被Killed：可能是内存限制，先把`--threads 4`改为`--threads 1`，并查看服务器日志。
- 网络不能访问包源：需使用服务器允许的包源或管理员提供的离线安装包。
- Score为0：先查看PICP是否低于90%，不是程序把MAE算错。区间覆盖率是硬门槛。

测试标签未公开，因此任何本地验证成绩都不能冒充排行榜成绩。模型输出用于本次匿名数据实验。
