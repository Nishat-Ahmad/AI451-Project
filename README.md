# LoRA: Low-Rank Adaptation of Large Language Models (From Scratch)

This project is an end-to-end, reproducible implementation of **LoRA (Low-Rank Adaptation)** built from scratch in PyTorch, based on the landmark paper:
> **LoRA: Low-Rank Adaptation of Large Language Models**  
> *Edward Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen (ICLR 2022)*  
> [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)

---

## 1. Key Idea & Mathematical Formulation

Adapting large pre-trained language models via full fine-tuning requires updating and storing all model parameters per task, which is memory-intensive and creates storage bottlenecks.

Instead of updating the full frozen pre-trained weight matrix $W_0 \in \mathbb{R}^{d \times k}$, LoRA parametrizes the task-specific update $\Delta W$ with two low-rank trainable decomposition matrices $B \in \mathbb{R}^{d \times r}$ and $A \in \mathbb{R}^{r \times k}$ (where rank $r \ll \min(d, k)$):

$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} B A x$$

### Core Design Rules
1. **Freezing:** The pre-trained backbone $W_0$ is frozen (`requires_grad=False`).
2. **Initialization:** $A \sim \mathcal{N}(0, \sigma^2)$ and $B = 0$. Thus, $\Delta W = BA = 0$ at the start of training.
3. **Scaling Factor:** The update is scaled by a constant factor $\frac{\alpha}{r}$.
4. **Zero-Latency Inference:** During deployment, the adapter can be permanently merged directly into the base weights:
   $$W = W_0 + \frac{\alpha}{r} B A$$
   introducing **0.0% additional inference latency**.

---

## 2. Differences from the Original Paper

| Dimension | Original Paper (Hu et al., 2022) | Our Implementation |
| :--- | :--- | :--- |
| **Code Implementation** | Microsoft `loralib` library package | **Custom PyTorch `LoRALinear` from scratch** with explicit forward, backward, merge, and unmerge methods. |
| **Model Scope** | RoBERTa (base/large), DeBERTa XXL (1.5B), GPT-2 (M/L), GPT-3 (175B) | **RoBERTa-base (125M)** |
| **Benchmark Tasks** | Full GLUE (8 tasks), NLG (E2E, WebNLG, DART), WikiSQL, SAMSum | **GLUE Subsets: MRPC** (sentence-pair) and **SST-2** (sentiment) |
| **MRPC Adaptation** | Initialized from best MNLI-adapted checkpoint | **Direct adaptation** from base pre-trained weights |
| **Baseline Comparisons**| BitFit, Adapter$^H$, Adapter$^L$, Adapter$^P$, AdapterDrop, PreEmbed, PreLayer | Direct comparison against standard **Full Fine-Tuning (FT)** |
| **Hardware** | Enterprise Tesla V100 (16/32GB) & Quadro RTX 8000 clusters | Single modern consumer GPU: **NVIDIA GeForce RTX 5060 (8GB VRAM)** |
| **Subspace Analysis** | SVD Grassmann similarity on GPT-3 96 layers | SVD Grassmann similarity on RoBERTa-base 12 layers across $r \in \{1, 2, 4, 8, 16\}$ |

---

## 3. Project Directory Structure

```
NLP/
├── README.md                      # Comprehensive project documentation
├── requirements.txt               # Dependencies (PyTorch, transformers, datasets, etc.)
├── setup_env.bat                  # One-click environment installer batch script
├── config.py                      # Centralized hyperparameters & experiment paths
├── src/
│   ├── __init__.py
│   ├── lora_layer.py              # Custom LoRALinear layer (W0, A, B, merge/unmerge)
│   ├── model.py                   # RoBERTa backbone freezing & Wq/Wv LoRA injection
│   ├── data.py                    # GLUE dataset loading & tokenization (MRPC / SST-2)
│   ├── utils.py                   # VRAM tracking, timer, metrics (accuracy, F1)
│   └── subspace.py                # Grassmann distance & SVD subspace similarity computation
├── tests/
│   └── test_lora.py               # Unit tests verifying mathematical correctness
├── scripts/
│   ├── train.py                   # Main training loop (Full Fine-Tuning vs. LoRA)
│   ├── rank_ablation.py           # Automated sweep across ranks r in [1, 2, 4, 8, 16]
│   ├── benchmark_latency.py       # Single-batch inference latency benchmark
│   ├── analyze_subspace.py        # Grassmann similarity SVD heatmaps
│   └── run_all_experiments.py     # Master CLI runner
├── checkpoints/                   # Saved model weights & LoRA state dicts
└── results/                       # CSV summaries, JSON logs, and visual plots
```

---

## 4. Setup & Installation

### Option A: Use existing CUDA PyTorch environment
If you already have a CUDA PyTorch venv (such as in `..\CV\venv`), simply install the missing NLP packages into it:

```powershell
..\CV\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Option B: Create a dedicated NLP virtual environment
```powershell
cd NLP
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

---

## 5. Step-by-Step Execution Guide

### Step 1: Run Unit Tests (Validates Custom `LoRALinear`)
Verify the tensor mathematics, initialization, weight merging, unmerging, and gradient flow:
```powershell
python -m unittest tests.test_lora
```
*Expected: 3 passing tests (`Ran 3 tests in ... OK`).*

---

### Step 2: Benchmark Inference Latency (Verifying 0 Overhead)
Test single-batch forward pass latency across base RoBERTa, unmerged LoRA, and merged LoRA:
```powershell
python scripts/benchmark_latency.py --seq_lengths 64 128 256 --num_trials 100
```
*Outputs:*
* `results/latency_benchmark_summary.csv`
* `results/latency_benchmark_plot.png` (demonstrating merged LoRA latency = base latency).

---

### Step 3: Train Full Fine-Tuning Baseline
Fine-tune all 125M parameters on MRPC:
```powershell
python scripts/train.py --task mrpc --mode full --epochs 5 --lr 2e-5 --batch_size 16
```
*Outputs:*
* `results/mrpc_full_results.json`
* `results/mrpc_full_curves.png`
* `checkpoints/mrpc_full_best.pt`

---

### Step 4: Train LoRA Fine-Tuning ($r=8, \alpha=8$)
Fine-tune only injected $W_q$ and $W_v$ low-rank matrices and classification head (~0.3M trainable parameters, ~99.7% reduction):
```powershell
python scripts/train.py --task mrpc --mode lora --rank 8 --alpha 8 --epochs 5 --lr 4e-4 --batch_size 16
```
*Outputs:*
* `results/mrpc_lora_r8_results.json`
* `results/mrpc_lora_r8_curves.png`
* `checkpoints/mrpc_lora_r8_best.pt`

---

### Step 5: Rank Ablation Sweep ($r \in \{1, 2, 4, 8, 16\}$)
Sweep through different ranks to test model performance and parameter trade-offs:
```powershell
python scripts/rank_ablation.py --task mrpc --ranks 1 2 4 8 16 --epochs 5
```
*Outputs:*
* `results/mrpc_rank_ablation_summary.csv`
* `results/mrpc_rank_ablation_plot.png`
* Checkpoints: `checkpoints/mrpc_lora_r{1,2,4,8,16}_best.pt`

---

### Step 6: Grassmann SVD Subspace Similarity Analysis
Evaluate whether different ranks learn overlapping intrinsic feature subspaces:
```powershell
python scripts/analyze_subspace.py --rank1 8 --rank2 16
```
*Outputs:*
* `results/subspace_plots/subspace_sim_query_r8_vs_r16.png`
* `results/subspace_plots/subspace_sim_value_r8_vs_r16.png`
* `results/subspace_plots/subspace_sim_random_gaussian_baseline.png` (matching Figures 3 & 4 in the paper).

---

### Or Run All Stages with One Command
```powershell
python scripts/run_all_experiments.py --stage all --task mrpc
```
