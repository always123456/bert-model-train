# 中文 BERT 情感分类

目标：在 `lansinuote/ChnSentiCorp` 上全量微调 `google-bert/bert-base-chinese`，区分负面（0）和正面（1）评论。模型使用 Hugging Face `BertForSequenceClassification`，训练循环使用 PyTorch。

当前可检查环境、预览和初始化训练配置，尚无训练或预测入口。参见[微调方案](./BERT微调方案.md)和[开发与验收清单](./TODO.md)。

## 环境检查

在项目根目录使用已配置的 Conda 环境。`requirements.txt` 记录直接依赖，不是整个 Conda 环境的导出文件。

```powershell
conda activate deep-learning-venv
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
python -m unittest discover -s tests -v
python -c "import sys, torch; print(sys.executable, torch.__version__, torch.cuda.is_available())"
python -m pip check
python -c "import torch, transformers, datasets, sklearn, numpy, matplotlib, tqdm; from transformers import BertForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, get_linear_schedule_with_warmup; from datasets import load_dataset; print('Imports OK')"
```

使用 CPU 版本 PyTorch 时，`torch.cuda.is_available()` 返回 `False` 属于预期。`tests/test_environment.py` 使用内存样本和随机初始化的微型 BERT，验证数据转换、指标计算、PNG 绘制、CPU 前向与反向传播，不下载预训练模型或数据集。

### 本机兼容性说明

- 在 Windows 上直接启动该解释器时，NumPy 矩阵求逆和 Matplotlib 导出 PNG 曾以 `0xc06d007f` 退出。以上 PowerShell 设置在当前会话生效，需在导入数值库前设置；离线测试也会在 Windows 上为本进程设置该默认值。不需要修改系统环境变量。
- 当前共享环境同时存在 pip 的 NumPy 2.4.4 和 Conda 的 2.5.3 元数据，实际 `numpy.__version__` 为 2.5.3。依赖文件按运行版本记录，请勿直接在该共享环境里强制重装 NumPy。

## 训练配置

激活 `deep-learning-venv` 后，在项目根目录执行：

```powershell
python config.py                 # 预览正式配置，输出 JSON，不写日志
python config.py --smoke         # 预览试跑配置
python config.py --smoke --init  # 初始化试跑目录、种子和日志，不启动训练
```

`TrainingConfig` 集中定义超参数。`smoke` 只控制输出路径；两种模式都采用 CPU 全量微调。模型和数据集使用固定的 Hugging Face 提交版本，预览时不访问网络。`id2label` 和 `label2id` 由同一个标签顺序生成；JSON 中的类别编号键是字符串，Python 中是整数。

`--init` 在当前进程设置 Python、NumPy 和 PyTorch 的随机种子，将生效配置和依赖版本输出到控制台并追加到对应日志。后续训练入口需在自身进程内使用 `with run_context(cfg) as logger:`，在进入上下文后再构建模型和打乱数据。单独运行配置命令不会影响其他进程的种子。

| 用途 | 正式运行 | 试跑（`--smoke`） |
|---|---|---|
| 训练日志 | `logs/train.log` | `logs/smoke/train.log` |
| 最优模型及续训断点 | `checkpoints/` | `checkpoints/smoke/` |
| 指标与图表 | `results/` | `results/smoke/` |

## 目录约定

| 位置 | 用途 |
|---|---|
| `config.py`、`utils.py` | 训练配置、路径、随机种子、版本和日志 |
| `dataset.py`、`model.py` | 数据准备、分词组批与分类模型加载 |
| `train.py`、`evaluate.py` | 全量微调、验证选优与独立测试 |
| `predict.py`、`visualize.py` | 单条文本推理、指标绘图 |
| `data/ChnSentiCorp/`、`models/bert-base-chinese/` | 数据集和预训练模型的本地缓存 |
| `checkpoints/best_model/`、`checkpoints/last_checkpoint.pt` | 最优模型目录和最近一轮的续训文件，两者用途不同 |
| `logs/`、`results/` | 运行日志、指标与图表 |

缓存和输出目录通过 `.gitkeep` 保留结构，实际数据、权重及运行产物不提交到 Git。
