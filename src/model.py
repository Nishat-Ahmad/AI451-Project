"""
Model adaptation utilities: injecting LoRA into RoBERTa, parameter freezing,
weight merging/unmerging, and parameter profiling.
"""
from typing import Dict, List, Tuple
import torch
import torch.nn as nn

try:
    from transformers import AutoModelForSequenceClassification
except ImportError:
    AutoModelForSequenceClassification = None

from .lora_layer import LoRALinear


def apply_lora_to_roberta(
    model: nn.Module,
    r: int = 8,
    lora_alpha: int = 8,
    lora_dropout: float = 0.0,
    target_modules: List[str] = ["query", "value"],
) -> nn.Module:
    """
    Injects custom LoRALinear layers into RoBERTa's self-attention module.
    Freezes all base model backbone parameters while keeping injected LoRA
    matrices (A and B) and the classification head trainable.

    In RoBERTa (Hugging Face implementation):
    Layer self-attention projections are located at:
        model.roberta.encoder.layer[i].attention.self.query
        model.roberta.encoder.layer[i].attention.self.value
    """
    # 1. Freeze entire model backbone first
    for param in model.parameters():
        param.requires_grad = False

    replaced_count = 0
    # 2. Traverse encoder layers and replace target linear projections
    if hasattr(model, "roberta") and hasattr(model.roberta, "encoder"):
        encoder = model.roberta.encoder
        for layer_idx, layer in enumerate(encoder.layer):
            self_attn = layer.attention.self
            for target_name in target_modules:
                if hasattr(self_attn, target_name):
                    orig_linear = getattr(self_attn, target_name)
                    if isinstance(orig_linear, nn.Linear):
                        lora_module = LoRALinear.from_linear(
                            linear=orig_linear,
                            r=r,
                            lora_alpha=lora_alpha,
                            lora_dropout=lora_dropout,
                        )
                        setattr(self_attn, target_name, lora_module)
                        replaced_count += 1

    # 3. Ensure the classification head remains trainable
    if hasattr(model, "classifier"):
        for param in model.classifier.parameters():
            param.requires_grad = True

    print(f"[Model Integration] Successfully injected {replaced_count} LoRALinear modules (targets: {target_modules}, r={r}, alpha={lora_alpha}).")
    return model


def merge_all_lora_weights(model: nn.Module):
    """Recursively merges LoRA weights in all LoRALinear modules of the model."""
    count = 0
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.merge()
            count += 1
    return count


def unmerge_all_lora_weights(model: nn.Module):
    """Recursively unmerges LoRA weights in all LoRALinear modules of the model."""
    count = 0
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.unmerge()
            count += 1
    return count


def get_trainable_parameters(model: nn.Module) -> Dict[str, float]:
    """
    Counts and returns total parameters, trainable parameters, and reduction percentage.
    """
    trainable_params = 0
    all_param = 0
    lora_params = 0

    for name, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
        if "lora_" in name:
            lora_params += param.numel()

    trainable_pct = 100 * trainable_params / all_param if all_param > 0 else 0
    reduction_ratio = all_param / trainable_params if trainable_params > 0 else 1.0

    return {
        "total_params": all_param,
        "trainable_params": trainable_params,
        "lora_params": lora_params,
        "trainable_percent": trainable_pct,
        "reduction_ratio": reduction_ratio,
    }


def save_lora_checkpoint(model: nn.Module, save_path: str):
    """
    Saves only the trainable LoRA parameters and classifier head.
    Drastically smaller file size compared to full 500MB RoBERTa checkpoint!
    """
    state_dict = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            state_dict[name] = param.data.cpu()
    torch.save(state_dict, save_path)
    print(f"[Checkpoint] Saved {len(state_dict)} trainable parameters to {save_path}")


def load_lora_checkpoint(model: nn.Module, load_path: str, device: str = "cpu"):
    """Loads saved LoRA weights into an injected model."""
    state_dict = torch.load(load_path, map_location=device)
    model_state = model.state_dict()
    for name, param in state_dict.items():
        if name in model_state:
            model_state[name].copy_(param)
    print(f"[Checkpoint] Loaded LoRA weights from {load_path}")
