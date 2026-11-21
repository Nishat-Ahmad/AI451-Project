"""
Source package for LoRA implementation and experiments.
"""
from .lora_layer import LoRALinear
from .model import (
    apply_lora_to_roberta,
    merge_all_lora_weights,
    unmerge_all_lora_weights,
    get_trainable_parameters,
    save_lora_checkpoint,
    load_lora_checkpoint
)
from .subspace import compute_subspace_similarity_matrix, plot_subspace_similarity_heatmap

__all__ = [
    "LoRALinear",
    "apply_lora_to_roberta",
    "merge_all_lora_weights",
    "unmerge_all_lora_weights",
    "get_trainable_parameters",
    "save_lora_checkpoint",
    "load_lora_checkpoint",
    "compute_subspace_similarity_matrix",
    "plot_subspace_similarity_heatmap",
]
