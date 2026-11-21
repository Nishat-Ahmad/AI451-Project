"""
Grassmann subspace distance and normalized subspace similarity via SVD.
Follows Edward Hu et al. (ICLR 2022) Section 7.2 & Appendix G.
"""
import os
from typing import Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch


def compute_subspace_similarity_matrix(
    A1: torch.Tensor,
    A2: torch.Tensor,
    max_i: Optional[int] = None,
    max_j: Optional[int] = None,
) -> np.ndarray:
    """
    Computes normalized subspace similarity based on Grassmann distance:
        phi(A1, A2, i, j) = ||U_{A1}^{i T} * U_{A2}^j||_F^2 / min(i, j) in [0, 1]

    Args:
        A1: LoRA adapter matrix from model 1 (shape: [r1, d])
        A2: LoRA adapter matrix from model 2 (shape: [r2, d])
        max_i: Maximum singular vectors to consider from A1 (defaults to r1)
        max_j: Maximum singular vectors to consider from A2 (defaults to r2)

    Returns:
        similarity_matrix: np.ndarray of shape (max_i, max_j) with values in [0, 1]
    """
    A1 = A1.detach().cpu().float()
    A2 = A2.detach().cpu().float()

    r1, d1 = A1.shape
    r2, d2 = A2.shape
    assert d1 == d2, f"Feature dimension mismatch: {d1} vs {d2}"

    max_i = min(r1, max_i) if max_i is not None else r1
    max_j = min(r2, max_j) if max_j is not None else r2

    # Perform SVD: A = U * S * Vh
    # In PyTorch: A is [r, d]. Vh is [r, d] orthonormal rows spanning the row space.
    # U_right has shape [d, r] where columns are orthonormal singular vectors.
    _, _, Vh1 = torch.linalg.svd(A1, full_matrices=False)
    _, _, Vh2 = torch.linalg.svd(A2, full_matrices=False)

    # Columns of V1 and V2 represent the orthonormal basis vectors in R^d
    V1 = Vh1.T[:, :max_i]  # shape: [d, max_i]
    V2 = Vh2.T[:, :max_j]  # shape: [d, max_j]

    sim_matrix = np.zeros((max_i, max_j), dtype=np.float32)

    for i in range(1, max_i + 1):
        V1_sub = V1[:, :i]  # [d, i]
        for j in range(1, max_j + 1):
            V2_sub = V2[:, :j]  # [d, j]
            # M = V1_sub^T @ V2_sub (shape: [i, j])
            M = torch.matmul(V1_sub.T, V2_sub)
            frobenius_sq = torch.norm(M, p="fro").item() ** 2
            sim_matrix[i - 1, j - 1] = frobenius_sq / min(i, j)

    return sim_matrix


def generate_random_gaussian_matrix(r: int, d: int) -> torch.Tensor:
    """Generates a random Gaussian matrix as a theoretical baseline for subspace similarity."""
    return torch.randn(r, d)


def plot_subspace_similarity_heatmap(
    sim_matrix: np.ndarray,
    title: str = "Grassmann Subspace Similarity",
    xlabel: str = "j (Singular Vectors of A2)",
    ylabel: str = "i (Singular Vectors of A1)",
    save_path: Optional[str] = None,
    cmap: str = "magma",
):
    """Plots and optionally saves a heatmap visualization of the subspace similarity matrix."""
    plt.figure(figsize=(7, 6))
    ax = sns.heatmap(
        sim_matrix,
        vmin=0.0,
        vmax=1.0,
        cmap=cmap,
        cbar_kws={"label": "Normalized Similarity $\\phi$"},
        annot=(sim_matrix.shape[0] <= 8 and sim_matrix.shape[1] <= 8),
        fmt=".2f",
    )
    plt.title(title, fontsize=12, fontweight="bold", pad=12)
    plt.xlabel(xlabel, fontsize=10)
    plt.ylabel(ylabel, fontsize=10)

    # Label indices starting from 1
    ax.set_xticks(np.arange(sim_matrix.shape[1]) + 0.5)
    ax.set_yticks(np.arange(sim_matrix.shape[0]) + 0.5)
    ax.set_xticklabels(np.arange(1, sim_matrix.shape[1] + 1))
    ax.set_yticklabels(np.arange(1, sim_matrix.shape[0] + 1))

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"[Subspace Plot] Saved heatmap to {save_path}")
    else:
        plt.show()
