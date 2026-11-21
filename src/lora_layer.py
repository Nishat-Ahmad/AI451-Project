"""
Custom LoRALinear layer implemented from scratch in PyTorch.
Follows Edward Hu et al. (ICLR 2022) - "LoRA: Low-Rank Adaptation of Large Language Models".
"""
import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """
    LoRA Linear Layer:
        h = W_0 x + (alpha / r) * B A x

    Where:
        - W_0 in R^{out_features x in_features} is the frozen pre-trained weight matrix.
        - A in R^{r x in_features} is initialized with Gaussian distribution.
        - B in R^{out_features x r} is initialized to zeros.
        - r << min(in_features, out_features) is the low-rank bottleneck.
        - alpha is the constant scaling hyperparameter.
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 8,
        lora_alpha: int = 8,
        lora_dropout: float = 0.0,
        bias: bool = True,
        merge_weights: bool = True,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.lora_alpha = lora_alpha
        self.merge_weights = merge_weights

        # Pre-trained base weight matrix (frozen)
        self.weight = nn.Parameter(torch.empty((out_features, in_features)), requires_grad=False)
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features), requires_grad=False)
        else:
            self.register_parameter("bias", None)

        if lora_dropout > 0.0:
            self.lora_dropout = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout = nn.Identity()

        # LoRA low-rank trainable decomposition matrices
        if r > 0:
            self.lora_A = nn.Parameter(torch.empty((r, in_features)))
            self.lora_B = nn.Parameter(torch.empty((out_features, r)))
            self.scaling = self.lora_alpha / self.r
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)
            self.scaling = 1.0

        # State tracking whether weights are merged into W_0
        self.merged = False
        self.reset_parameters()

    def reset_parameters(self):
        """
        Initializes base weights using standard Kaiming uniform (if creating layer afresh),
        and LoRA matrices: A ~ Normal(0, 1/r) or Kaiming uniform, B = 0.
        """
        # If weight is not yet initialized from pre-trained model:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

        if self.r > 0:
            # Paper: A is initialized with Gaussian N(0, sigma^2) and B is initialized to 0
            # sigma = 1 / sqrt(r) or 1 / r
            nn.init.normal_(self.lora_A, mean=0.0, std=1.0 / math.sqrt(self.r))
            nn.init.zeros_(self.lora_B)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        r: int = 8,
        lora_alpha: int = 8,
        lora_dropout: float = 0.0,
    ) -> "LoRALinear":
        """
        Creates a LoRALinear layer directly wrapping an existing pre-trained nn.Linear layer.
        Copies over weights and bias, and keeps them frozen.
        """
        has_bias = linear.bias is not None
        lora_layer = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias=has_bias,
        )

        with torch.no_grad():
            lora_layer.weight.copy_(linear.weight.data)
            if has_bias:
                lora_layer.bias.copy_(linear.bias.data)

        # Freeze base parameters
        lora_layer.weight.requires_grad = False
        if has_bias:
            lora_layer.bias.requires_grad = False

        return lora_layer

    def merge(self):
        """
        Merges delta W = (alpha / r) * B @ A directly into W_0 for zero-overhead inference.
        W = W_0 + (alpha / r) * B @ A
        """
        if not self.merged and self.r > 0:
            # B: (out_features, r), A: (r, in_features) -> delta_w: (out_features, in_features)
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            self.weight.data.add_(delta_w)
            self.merged = True

    def unmerge(self):
        """
        Subtracts delta W from W_0 to restore the original frozen pre-trained weights.
        W_0 = W - (alpha / r) * B @ A
        """
        if self.merged and self.r > 0:
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            self.weight.data.sub_(delta_w)
            self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass:
        - If merged or r == 0: standard F.linear(x, W, b)
        - If unmerged: F.linear(x, W_0, b) + (alpha / r) * (dropout(x) @ A^T @ B^T)
        """
        if self.r > 0 and not self.merged:
            # Base frozen forward pass: x @ W_0^T + b
            result = F.linear(x, self.weight, bias=self.bias)
            # LoRA low-rank path: (x @ A^T) @ B^T * scaling
            # Shape check:
            # x: [..., in_features]
            # A^T: [in_features, r] -> x @ A^T: [..., r]
            # B^T: [r, out_features] -> (x @ A^T) @ B^T: [..., out_features]
            dropped_x = self.lora_dropout(x)
            lora_out = (dropped_x @ self.lora_A.T @ self.lora_B.T) * self.scaling
            return result + lora_out
        else:
            return F.linear(x, self.weight, bias=self.bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"r={self.r}, lora_alpha={self.lora_alpha}, scaling={self.scaling:.4f}, "
            f"merged={self.merged}"
        )
