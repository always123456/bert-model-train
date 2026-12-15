"""离线验收依赖与 CPU 计算，不读取项目数据或预训练权重。"""

import os
import unittest
from io import BytesIO

# 仅影响本次测试进程，避免 Windows 下 MKL 在绘图时异常退出。
if os.name == "nt":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import torch
from datasets import Dataset
from matplotlib.figure import Figure
from sklearn.metrics import f1_score
from transformers import BertConfig, BertForSequenceClassification
from transformers.modeling_outputs import SequenceClassifierOutput


class EnvironmentTest(unittest.TestCase):
    def test_dataset_metrics_and_rendering(self) -> None:
        samples: Dataset = Dataset.from_dict({"label": [0, 1]})
        labels: torch.Tensor = samples.with_format("torch")[:]["label"]
        self.assertEqual(labels.tolist(), [0, 1])
        self.assertEqual(f1_score(labels.numpy(), [0, 1], average="macro"), 1.0)

        figure: Figure = Figure()
        figure.subplots().plot(labels.numpy())
        image: BytesIO = BytesIO()
        figure.savefig(image, format="png")
        self.assertTrue(image.getvalue().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_cpu_forward_and_backward(self) -> None:
        # 仅验证计算链路，随机初始化的小模型不用于实际情感分类。
        config: BertConfig = BertConfig(
            vocab_size=16,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            num_labels=2,
        )
        model: BertForSequenceClassification = BertForSequenceClassification(config).cpu()
        ids: torch.Tensor = torch.tensor([[2, 6, 3], [2, 7, 3]])
        output: SequenceClassifierOutput = model(
            input_ids=ids, attention_mask=torch.ones_like(ids), labels=torch.tensor([0, 1])
        )
        self.assertEqual(output.logits.shape, (2, 2))
        self.assertTrue(torch.isfinite(output.loss).item())
        output.loss.backward()
        for name, parameter in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all().item())
