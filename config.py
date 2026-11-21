"""
Central configuration for LoRA vs. Full Fine-Tuning reproduction experiments.
"""
import os
from dataclasses import dataclass, field
from typing import List

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
CHECKPOINTS_DIR = os.path.join(PROJECT_ROOT, "checkpoints")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)


@dataclass
class ModelConfig:
    model_name_or_path: str = "roberta-base"
    target_modules: List[str] = field(default_factory=lambda: ["query", "value"])
    r: int = 8
    lora_alpha: int = 8
    lora_dropout: float = 0.0
    bias: str = "none"  # "none", "all", or "lora_only"


@dataclass
class TrainingConfig:
    task_name: str = "mrpc"  # "mrpc" or "sst2"
    mode: str = "lora"       # "lora" or "full"
    learning_rate: float = 4e-4  # Paper uses 4e-4 / 5e-4 for RoBERTa LoRA
    ft_learning_rate: float = 2e-5  # Standard for full fine-tuning
    num_train_epochs: int = 10     # Paper uses 10-30 epochs for MRPC
    per_device_train_batch_size: int = 16
    per_device_eval_batch_size: int = 32
    warmup_ratio: float = 0.06
    weight_decay: float = 0.01
    max_seq_length: int = 128
    seed: int = 42
    output_dir: str = CHECKPOINTS_DIR
    results_dir: str = RESULTS_DIR


@dataclass
class AblationConfig:
    ranks: List[int] = field(default_factory=lambda: [1, 2, 4, 8, 16])
    alpha: int = 8
    task_name: str = "mrpc"
    epochs: int = 5
    batch_size: int = 16
    learning_rate: float = 4e-4
