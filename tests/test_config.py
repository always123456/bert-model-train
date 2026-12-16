"""训练配置的离线验收测试。"""

import json
import os
import random
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

# unittest 按文件名发现测试，不能依赖 test_environment 先导入。
if os.name == "nt":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np
import torch

import config
import utils


class TrainingConfigTest(unittest.TestCase):
    def test_defaults_and_labels(self) -> None:
        cfg: config.TrainingConfig = config.TrainingConfig()
        self.assertEqual(cfg.model_id, "google-bert/bert-base-chinese")
        self.assertEqual(cfg.dataset_id, "lansinuote/ChnSentiCorp")
        self.assertRegex(cfg.model_revision, r"^[0-9a-f]{40}$")
        self.assertRegex(cfg.dataset_revision, r"^[0-9a-f]{40}$")
        self.assertEqual((cfg.train_mode, cfg.device, cfg.seed), ("full", "cpu", 42))
        self.assertEqual((cfg.max_length, cfg.batch_size, cfg.num_epochs), (128, 8, 3))
        self.assertEqual(cfg.gradient_accumulation_steps, 1)
        self.assertEqual(cfg.num_labels, 2)
        self.assertEqual(cfg.id2label, {0: "负面", 1: "正面"})
        self.assertEqual(cfg.label2id, {"负面": 0, "正面": 1})

    def test_smoke_shares_caches_but_not_outputs(self) -> None:
        root: Path = Path(__file__).resolve().parents[1]
        formal: config.RunPaths = config.TrainingConfig().paths
        smoke: config.RunPaths = config.TrainingConfig(smoke=True).paths
        self.assertEqual(formal.model_cache, root / "models/bert-base-chinese")
        self.assertEqual(formal.dataset_cache, root / "data/ChnSentiCorp")
        self.assertEqual(formal.model_cache, smoke.model_cache)
        self.assertEqual(formal.dataset_cache, smoke.dataset_cache)
        self.assertEqual(formal.best_model, root / "checkpoints/best_model")
        self.assertEqual(
            formal.last_checkpoint, root / "checkpoints/last_checkpoint.pt"
        )
        self.assertEqual(formal.log_file, root / "logs/train.log")
        self.assertEqual(formal.results_dir, root / "results")
        self.assertEqual(smoke.best_model, root / "checkpoints/smoke/best_model")
        self.assertEqual(
            smoke.last_checkpoint, root / "checkpoints/smoke/last_checkpoint.pt"
        )
        self.assertEqual(smoke.log_file, root / "logs/smoke/train.log")
        self.assertEqual(smoke.results_dir, root / "results/smoke")

    def test_reject_invalid_settings_before_startup(self) -> None:
        with self.assertRaisesRegex(ValueError, "batch_size"):
            config.TrainingConfig(batch_size=0)
        with self.assertRaisesRegex(ValueError, "batch_size"):
            config.TrainingConfig(batch_size=True)
        with self.assertRaisesRegex(ValueError, "gradient_accumulation_steps"):
            config.TrainingConfig(gradient_accumulation_steps=-1)
        with self.assertRaisesRegex(ValueError, "max_length"):
            config.TrainingConfig(max_length=513)
        with self.assertRaisesRegex(ValueError, "seed"):
            config.TrainingConfig(seed=-1)
        with self.assertRaisesRegex(ValueError, "warmup_ratio"):
            config.TrainingConfig(warmup_ratio=1.1)
        with self.assertRaisesRegex(ValueError, "bert_learning_rate"):
            config.TrainingConfig(bert_learning_rate=float("nan"))

    def test_seed_repeats_all_three_random_sequences(self) -> None:
        def draw() -> tuple[float, float, float]:
            return random.random(), float(np.random.random()), float(torch.rand(()))

        utils.set_seed(42)
        first: tuple[float, float, float] = draw()
        utils.set_seed(42)
        self.assertEqual(first, draw())
        utils.set_seed(43)
        self.assertNotEqual(first, draw())

    def test_preview_uses_effective_values_without_writing(self) -> None:
        with TemporaryDirectory() as directory:
            root: Path = Path(directory)
            cfg: config.TrainingConfig = config.TrainingConfig(
                project_root=root, batch_size=4, gradient_accumulation_steps=2
            )
            snapshot: dict[str, object] = json.loads(utils.describe_run(cfg))
            self.assertEqual(snapshot["batch_size"], 4)
            self.assertEqual(snapshot["gradient_accumulation_steps"], 2)
            self.assertEqual(snapshot["id2label"], {"0": "负面", "1": "正面"})
            versions: object = snapshot["versions"]
            assert isinstance(versions, dict)
            self.assertEqual(versions["numpy"], np.__version__)
            self.assertEqual(versions["torch"], torch.__version__)
            self.assertEqual(list(root.iterdir()), [])

    def test_run_logs_once_per_start_and_closes_files(self) -> None:
        console: StringIO = StringIO()
        with TemporaryDirectory() as directory, redirect_stdout(console):
            root: Path = Path(directory)
            cfg: config.TrainingConfig = config.TrainingConfig(
                project_root=root, smoke=True
            )
            with utils.run_context(cfg) as logger:
                logger.info("第一次运行")
            with utils.run_context(cfg) as logger:
                logger.info("第二次运行")

            log: str = cfg.paths.log_file.read_text(encoding="utf-8")
            for text in (console.getvalue(), log):
                self.assertEqual(text.count("第一次运行"), 1)
                self.assertEqual(text.count("第二次运行"), 1)
                self.assertEqual(text.count(cfg.model_revision), 2)
                self.assertEqual(text.count(cfg.dataset_revision), 2)
            self.assertTrue(cfg.paths.results_dir.is_dir())
            self.assertTrue(cfg.paths.last_checkpoint.parent.is_dir())
            self.assertFalse((root / "logs/train.log").exists())
            self.assertFalse(cfg.paths.last_checkpoint.exists())
            self.assertFalse(logger.handlers)
