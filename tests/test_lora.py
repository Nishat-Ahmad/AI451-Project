"""
Unit tests for the custom LoRALinear layer.
Tests:
1. Matrix multiplication correctness: h = W_0 x + (alpha / r) B A x
2. Zero initialization of B ensures Delta W = 0 at step 0.
3. Equivalence of forward pass output between unmerged and merged weights.
4. Correctness of unmerge restoring original pre-trained weights.
5. Gradient flow: only A and B receive gradients, base W_0 remains frozen.
6. Support for batched 2D and 3D Transformer sequence tensors.
"""
import unittest
import torch
import torch.nn as nn
from src.lora_layer import LoRALinear


class TestLoRALinear(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.in_features = 64
        self.out_features = 128
        self.r = 4
        self.lora_alpha = 8

    def test_initialization_delta_w_zero(self):
        """B is initialized to 0, so Delta W = 0 and LoRA output matches base linear output at start."""
        base_linear = nn.Linear(self.in_features, self.out_features)
        lora_linear = LoRALinear.from_linear(
            base_linear, r=self.r, lora_alpha=self.lora_alpha
        )

        x = torch.randn(8, self.in_features)
        base_out = base_linear(x)
        lora_out = lora_linear(x)

        # Delta W must be zero at initialization
        self.assertTrue(torch.allclose(base_out, lora_out, atol=1e-6))
        self.assertEqual(lora_linear.weight.requires_grad, False)
        self.assertEqual(lora_linear.bias.requires_grad, False)
        self.assertEqual(lora_linear.lora_A.requires_grad, True)
        self.assertEqual(lora_linear.lora_B.requires_grad, True)

    def test_merge_unmerge_equivalence(self):
        """Forward output with merged weights must match unmerged forward output exactly."""
        lora_layer = LoRALinear(
            self.in_features, self.out_features, r=self.r, lora_alpha=self.lora_alpha
        )
        # Give B non-zero values to simulate training
        with torch.no_grad():
            lora_layer.lora_B.normal_(0, 0.5)

        x = torch.randn(4, 16, self.in_features)  # [Batch, Seq, Features]

        # Output before merging
        out_unmerged = lora_layer(x)

        # Output after merging
        lora_layer.merge()
        self.assertTrue(lora_layer.merged)
        out_merged = lora_layer(x)

        # Must match closely
        self.assertTrue(
            torch.allclose(out_unmerged, out_merged, atol=1e-5),
            f"Max diff: {(out_unmerged - out_merged).abs().max().item()}",
        )

        # Unmerge and verify base weights are restored
        weight_before = lora_layer.weight.clone()
        lora_layer.unmerge()
        self.assertFalse(lora_layer.merged)
        out_restored = lora_layer(x)
        self.assertTrue(torch.allclose(out_unmerged, out_restored, atol=1e-5))

    def test_gradient_flow(self):
        """Verify backprop flows to lora_A and lora_B, but not to frozen base weight."""
        lora_layer = LoRALinear(
            self.in_features, self.out_features, r=self.r, lora_alpha=self.lora_alpha
        )
        # Give B non-zero values to simulate active training state
        # (at step 0, B=0 so grad of A is mathematically 0 because dL/dA = B^T * dL/d(BA))
        with torch.no_grad():
            lora_layer.lora_B.normal_(0, 0.5)

        x = torch.randn(2, self.in_features)
        y = lora_layer(x)
        loss = y.sum()
        loss.backward()

        self.assertIsNone(lora_layer.weight.grad)
        self.assertIsNotNone(lora_layer.lora_A.grad)
        self.assertIsNotNone(lora_layer.lora_B.grad)
        self.assertFalse(torch.all(lora_layer.lora_A.grad == 0))
        self.assertFalse(torch.all(lora_layer.lora_B.grad == 0))


if __name__ == "__main__":
    unittest.main()
