"""中文 BERT 全量微调配置。导入模块或构造配置时不访问网络、不创建目录。"""

import argparse
import os
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Final, Literal

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent
# 元组下标就是数据集的类别编号，两种映射均由同一个顺序生成。
LABELS: Final[tuple[str, str]] = ("负面", "正面")   # 类别标签🏷️


@dataclass(frozen=True, slots=True)
class RunPaths:
    """一次训练运行所需的输入缓存和输出路径。"""

    model_cache: Path                   # 缓存预训练 BERT model
    dataset_cache: Path                 # 缓存原始数据集
    best_model: Path                    # 保存验证集表现最好的微调模型
    last_checkpoint: Path               # 保存最近一次训练断点，用于恢复训练
    log_file: Path                      # 记录训练日志
    results_dir: Path                   # 保存评估指标、可视化图表等结果


# frozen ：实例创建后，不允许通过普通赋值修改字段
# slots : 限制实例属性，避免随意添加新属性
# kw_only : 创建实例时，必须使用关键字参数
@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingConfig:
    """训练参数的只读快照。smoke 只区分输出位置，不改变微调范围。"""

    project_root: Path = PROJECT_ROOT                                       # 项目根目录
    smoke: bool = False                                                     # smoke test ，正式训练之前，是否检查训练流程能否正常进行

    # 固定 Hub 提交，避免远程 main 更新导致两次实验使用不同的输入。
    model_id: str = "google-bert/bert-base-chinese"                         # 预训练模型标识
    model_revision: str = "8f23c25b06e129b6c986331a13d8d025a92cf0ea"        # 预训练模型版本，Hugging face 仓库 commit ID
    dataset_id: str = "lansinuote/ChnSentiCorp"                             # 数据集标识
    dataset_revision: str = "b0c4c119c3fb33b8e735969202ef9ad13d717e5a"      # 数据集版本

    # 本项目目前只支持 CPU 全量微调，不能通过试跑选项冻结编码器。
    train_mode: Literal["full"] = field(default="full", init=False)         # 模型微调方式，Full Fine-tuning
                                                                            # Literal : 限制变量的具体取值
    device: Literal["cpu"] = field(default="cpu", init=False)               # field(init=False) : 不允许通过初始化构造函数传入该字段
    seed: int = 42                                                          # 控制随机种子，深度学习训练过程中随机过程，如：新分类头权重随机初始化、训练集样本随机打乱、Dropout层随机失活
                                                                            # 保证两次训练的结果一致。
    max_length: int = 128  # 包含 [CLS] 和 [SEP]，实际组批时，如果文本不足最大长度，采用动态填充 [PAD]，至当前批次中最长序列的长度。
                           # 最大输入 Token 序列长度
                           # [CLS]:分类任务使用的特殊起始标记；[SEP]:序列分隔或结束标志
    batch_size: int = 8
    gradient_accumulation_steps: int = 1  # 每累积多少批梯度执行一次参数更新。
    num_workers: int = 0  # 主要传递给 DataLoader，控制使用多少个额外的子进程来加载和处理数据(即准备好Batch)
                          # ≠ Pytorch执行矩阵运算时使用的 CPU 线程数量
    num_epochs: int = 3   # epoches

    # 新分类头随机初始化，使用比预训练主体更大的目标学习率。
    bert_learning_rate: float = 2e-5            # Bert 主体学习率较小，应用于： Embedding/Transformer Encoder/Pooler
    classifier_learning_rate: float = 1e-4      # 分类头学习率 较大，应用于：最后的分类层， Dropout -> Linear

    # 正则化与训练稳定性配置
    weight_decay: float = 0.01                  # 权值衰减
    classifier_dropout: float = 0.1             # 分类头随机失活概率，Dropout
    warmup_ratio: float = 0.1  # 学习率预热比例，从较小学习率逐步增加到目标学习率，按优化器更新次数计算，而不是按批次数计算。
    max_grad_norm: float = 1.0 # 梯度裁剪✂️，最大梯度范数

    # 早停机制
    patience: int = 2  # 验证集 Macro-F1 连续未提升的容忍轮数。

    def __post_init__(self) -> None:
        """在创建目录或加载模型前拒绝无效超参数。"""
        """ dataclasses 模块专用初始化后处理方法"""
        # bool 是 int 的子类，但 True 不应该被当作 batch_size=1。
        counts: dict[str, int] = {
            "batch_size": self.batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "num_epochs": self.num_epochs,
            "patience": self.patience,
        }
        for name, count in counts.items():
            if type(count) is not int or count <= 0:
                raise ValueError(f"{name} 必须是正整数")

        # NumPy 的全局随机种子要求无符号 32 位整数。
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed 必须在 [0, 2**32) 内")
        if type(self.max_length) is not int or not 3 <= self.max_length <= 512:
            raise ValueError("max_length 必须在 3 到 512 之间，含两个特殊标记")
        if type(self.num_workers) is not int or self.num_workers < 0:
            raise ValueError("num_workers 必须是非负整数")

        positive: dict[str, float] = {
            "bert_learning_rate": self.bert_learning_rate,
            "classifier_learning_rate": self.classifier_learning_rate,
            "max_grad_norm": self.max_grad_norm,
        }
        for name, value in positive.items():
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} 必须是有限正数")
        if not isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay 必须是有限非负数")
        if not 0 <= self.classifier_dropout < 1:
            raise ValueError("classifier_dropout 必须在 [0, 1) 内")
        if not 0 <= self.warmup_ratio <= 1:
            raise ValueError("warmup_ratio 必须在 [0, 1] 内")

    # Getters ：
    @property
    def num_labels(self) -> int:
        """分类头的输出维度。"""
        return len(LABELS)  # 2 二分类

    @property
    def id2label(self) -> dict[int, str]:                           # 数字编号 -> 类别标签🏷️
        """返回独立字典，避免外部修改影响其他模块。"""
        return dict(enumerate(LABELS))  # 下标即为类别编号

    @property
    def label2id(self) -> dict[str, int]:                           # 文本标签🏷️ -> 数字编号
        """供 Hugging Face 配置使用的反向映射。"""
        return {label: index for index, label in enumerate(LABELS)}

    @property
    def paths(self) -> RunPaths:
        """共享原始资源，但不让试跑覆盖正式模型、断点、日志和指标。"""
        """路径的生成逻辑集中，其他模块只负责使用，便于后期维护"""
        root: Path = self.project_root                              # 项目根目录
        subdir: str = "smoke" if self.smoke else ""                 # 隔离正式训练与 smoke test 的输出路径
        checkpoints: Path = root / "checkpoints" / subdir           # checkpoints : 模型在训练中的某一个时刻的状态快照，存档💾
        return RunPaths(
            model_cache=root / "models" / "bert-base-chinese",
            dataset_cache=root / "data" / "ChnSentiCorp",
            best_model=checkpoints / "best_model",
            last_checkpoint=checkpoints / "last_checkpoint.pt",
            log_file=root / "logs" / subdir / "train.log",
            results_dir=root / "results" / subdir,
        )

# 遇 checkpoints ，计划保存内容：
# 模型参数  +  优化器状态  +  学习率调度器状态  +  Epoch  +  Global Step  +  最佳验证集分数  +
# 早停计数器  +  训练配置  +  随机状态


# main() : 用于独立测试初始化逻辑
def main() -> None:
    """默认只预览配置；显式指定 --init 才初始化日志和输出目录。"""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="使用试跑输出目录")
    parser.add_argument("--init", action="store_true", help="设置种子并记录启动配置")
    args: argparse.Namespace = parser.parse_args()
    cfg: TrainingConfig = TrainingConfig(smoke=args.smoke)          # 仅通过命令行指定是否使用smoke test，其余训练参数均使用默认值

    # Windows 下在加载 NumPy 和 PyTorch 之前设置，不覆盖用户已有配置。
    if os.name == "nt":
        os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
    from utils import describe_run, run_context

    # --init : 是否执行训练运行环境的初始化：
    # 1. 创建训练所需要的输出目录
    # 2. 初始化日志系统
    # 3. 记录本次运行的配置快照
    # 4. 设置全局随机种子
    # 5. 输出初始化完成信息，并释放日志资源
    if args.init:
        with run_context(cfg) as logger:
            logger.info("配置初始化完成，未启动训练。")
    else:
        print(describe_run(cfg))


if __name__ == "__main__":
    main()
