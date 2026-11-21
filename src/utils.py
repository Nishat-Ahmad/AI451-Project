"""
Logging, profiling, seeding, and evaluation metrics utilities.
"""
import os
import random
import time
from typing import Dict
import numpy as np
import torch


def set_seed(seed: int = 42):
    """Sets random seeds across Python, NumPy, and PyTorch for deterministic runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class VRAMTracker:
    """Tracks peak GPU VRAM allocation in MB."""
    def __init__(self, device: torch.device):
        self.device = device
        self.peak_mb = 0.0

    def __enter__(self):
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.empty_cache()
        return self

    def get_peak_mb(self) -> float:
        if self.device.type == "cuda":
            return float(torch.cuda.max_memory_allocated(self.device) / (1024 * 1024))
        return 0.0

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.device.type == "cuda":
            self.peak_mb = self.get_peak_mb()


def compute_metrics(task_name: str, preds: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """
    Computes validation metrics:
    - Accuracy for both MRPC and SST-2
    - F1-score for MRPC (standard GLUE metric)
    """
    preds = np.argmax(preds, axis=1) if preds.ndim > 1 else preds
    accuracy = (preds == labels).mean() * 100.0

    metrics = {"accuracy": float(accuracy)}

    if task_name.lower() == "mrpc":
        # Compute F1 score
        tp = np.logical_and(preds == 1, labels == 1).sum()
        fp = np.logical_and(preds == 1, labels == 0).sum()
        fn = np.logical_and(preds == 0, labels == 1).sum()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        metrics["f1"] = float(f1 * 100.0)

    return metrics
