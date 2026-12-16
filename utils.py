"""初始化训练运行环境：随机种子、版本记录与日志。""" """config.py --init 执行"""

from __future__ import annotations

import json
import logging
import platform
import random
import sys
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import asdict
from importlib.metadata import version
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from config import RunPaths, TrainingConfig


def set_seed(seed: int) -> None:
    """在创建模型和打乱数据之前，重置三个库的全局随机数生成器。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def describe_run(cfg: TrainingConfig) -> str:
    """生成可读的 JSON 配置快照，预览和实际启动共用同一份内容。"""
    """读取依赖库版本，配置信息转换成字典，生成 JSON 字符串"""
    # 本机 NumPy 存在两份安装元数据；以实际导入的版本为准。
    versions: dict[str, str] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
    }
    for package in ("transformers", "datasets", "scikit-learn", "matplotlib", "tqdm"):
        versions[package] = version(package)

    # asdict 只包含数据类字段，需显式补上由属性推导的标签和路径。
    snapshot: dict[str, object] = {
        **asdict(cfg),
        "num_labels": cfg.num_labels,
        "id2label": cfg.id2label,
        "label2id": cfg.label2id,
        "paths": asdict(cfg.paths),
        "versions": versions,
    }
    return json.dumps(snapshot, ensure_ascii=False, indent=2, default=str)

# 上下文管理器：管理资源的申请、使用和释放。 例，open() 返回的文件对象就是一个上下文管理器
# 上下文管理器装饰器， 生成器函数   ->   可以配合 with 语句使用的上下文管理器工厂
@contextmanager
def run_context(cfg: TrainingConfig) -> Generator[logging.Logger, None, None]:# Generator[YieldType, SendType, ReturnType]
    """初始化一次运行，退出时释放日志文件，即使训练中途抛出异常。"""
    paths: RunPaths = cfg.paths
    paths.log_file.parent.mkdir(parents=True, exist_ok=True)
    paths.last_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    paths.results_dir.mkdir(parents=True, exist_ok=True)

    # 独立的日志器不接管根日志器，避免第三方库的输出重复写入训练日志。
    logger: logging.Logger = logging.Logger("bert.train", level=logging.INFO)
    console: logging.StreamHandler = logging.StreamHandler(sys.stdout)
    log_file: logging.FileHandler = logging.FileHandler(
        paths.log_file, mode="a", encoding="utf-8"
    )
    formatter: logging.Formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(message)s"
    )
    log_file.setFormatter(formatter)
    logger.addHandler(console)
    logger.addHandler(log_file)
    try:
        logger.info("运行配置：\n%s", describe_run(cfg))
        # 初始化依赖和日志后再设种子，使模型初始化从确定的随机序列开始。
        set_seed(cfg.seed)
        yield logger
    finally:
        for handler in (console, log_file):
            logger.removeHandler(handler)
            handler.close()
