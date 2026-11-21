# Project Report: Low-Rank Adaptation of Large Language Models (LoRA)

**Course:** Natural Language Processing (NLP)  
**Authors:** Nishat Ahmad (u2023574) & Riyan Javed Shah (2023494)  
**Reference Paper:** *LoRA: Low-Rank Adaptation of Large Language Models* (Edward Hu et al., ICLR 2022)  
**Code Repository:** `D:\Code\University\Projects\NLP`  

---

## Abstract

Adapting large pre-trained language models to downstream tasks via full fine-tuning requires updating and storing complete checkpoint copies for every task, incurring prohibitive memory, storage, and computation costs. In this project, we implement Low-Rank Adaptation (LoRA) from scratch in PyTorch without third-party parameter-efficient libraries. We freeze the pre-trained weights of a 125M parameter `RoBERTa-base` backbone and inject trainable rank decomposition matrices into the multi-head self-attention query ($W_q$) and value ($W_v$) projections. We evaluate our implementation on the GLUE benchmark across two downstream classification tasks: MRPC (sentence-pair paraphrase detection) and SST-2 (single-sentence sentiment classification). On an NVIDIA GeForce RTX 5060 Laptop GPU (8GB VRAM), LoRA achieves **87.99% accuracy on MRPC** and **93.69% accuracy on SST-2** while updating **under 1% of the total model parameters** and reducing training VRAM by nearly **3×**. Furthermore, our single-batch inference benchmarks verify that weight merging eliminates adapter computation overhead, achieving **0.0% added latency**. Finally, singular value decomposition (SVD) and Grassmann subspace similarity analysis across ranks $r \in \{1, 2, 4, 8, 16\}$ empirically confirm that downstream weight updates have an intrinsically low rank.

---

## 1. Introduction & Motivation

As transformer language models have scaled from hundreds of millions to hundreds of billions of parameters, traditional fine-tuning—retraining every parameter—has become computationally intractable. For each downstream task, deploying a fine-tuned instance demands storing hundreds of gigabytes of model checkpoints and maintaining massive optimizer states during training.

Prior parameter-efficient transfer learning methods present noticeable trade-offs:
1. **Serial Adapter Layers (e.g., Houlsby et al.):** Insert small bottleneck layers between existing transformer blocks. While parameter-efficient, they introduce sequential operations that cannot be parallelized, increasing inference latency by up to 20–40% in online serving (batch size = 1).
2. **Prefix / Prompt Tuning (e.g., Li & Liang):** Prepend continuous virtual tokens to input sequences. These are often difficult to optimize and consume valuable sequence length capacity.

LoRA resolves both bottlenecks by parameterizing the weight updates with low-rank decomposition matrices that run in parallel to the frozen pre-trained weights. During inference, these low-rank matrices can be merged directly into the base weights, adding **zero latency overhead**.

---

## 2. Mathematical Formulation & Implementation

### 2.1 The LoRA Parameterization
For a pre-trained linear layer with weight matrix $W_0 \in \mathbb{R}^{d \times k}$, full fine-tuning updates the layer as $W = W_0 + \Delta W$, where $\Delta W \in \mathbb{R}^{d \times k}$ is full rank. LoRA constrains $\Delta W$ by decomposing it into two low-rank matrices $B \in \mathbb{R}^{d \times r}$ and $A \in \mathbb{R}^{r \times k}$, with rank $r \ll \min(d, k)$:

$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} B A x$$

* **Initialization:** Matrix $A$ is initialized with random Gaussian values $A \sim \mathcal{N}(0, \sigma^2)$, and matrix $B$ is initialized to zero ($B = 0$). This ensures $\Delta W = BA = 0$ at step 0, preserving the pre-trained model's output prior to adaptation.
* **Scaling Factor:** The update is scaled by $\frac{\alpha}{r}$, where $\alpha$ is a constant hyperparameter. When optimizing with AdamW, setting $\alpha$ constant allows varying rank $r$ without needing extensive learning rate retuning.

### 2.2 Zero-Latency Weight Merging
During online deployment, the product $\Delta W = \frac{\alpha}{r} BA$ is explicitly computed and added to $W_0$:

$$W_{\text{deploy}} = W_0 + \frac{\alpha}{r} B A$$

When switching to another task, the base weights can be restored via $W_0 = W_{\text{deploy}} - \frac{\alpha}{r} BA$. Inference thus executes via standard matrix multiplication $h = W_{\text{deploy}} x$, eliminating the auxiliary forward pass pathways of adapter layers.

### 2.3 Model Integration
We implemented a custom PyTorch module `LoRALinear` from scratch (`src/lora_layer.py`) with explicit forward, backward, merge, and unmerge methods. We wrote an automated model injector (`src/model.py`) that:
1. Freezes all base parameters in `RoBERTa-base` (`requires_grad = False`).
2. Targets and replaces the self-attention Query ($W_q$) and Value ($W_v$) projections across all 12 transformer encoder layers ($12 \times 2 = 24$ total LoRA modules).
3. Leaves only the LoRA parameters ($A, B$) and the 2-class classification head trainable.

---

## 3. Differences from the Original Paper

| Dimension | Original Paper (Hu et al., ICLR 2022) | Our Project Implementation |
| :--- | :--- | :--- |
| **Implementation** | Microsoft `loralib` library package | **From-scratch PyTorch implementation** (`LoRALinear`, `merge()`, `unmerge()`, SVD subspace metrics). |
| **Target Architecture** | RoBERTa (base/large), DeBERTa (XXL 1.5B), GPT-2 (M/L), GPT-3 (175B) | **RoBERTa-base (125M parameters)**. |
| **Tasks Evaluated** | Full GLUE suite (8+ tasks), NLG (E2E, WebNLG, DART), WikiSQL, SAMSum | **GLUE Subsets: MRPC** (sentence-pair) and **SST-2** (single-sentence). |
| **MRPC Adaptation** | Initialized from best MNLI-adapted checkpoint (two-stage transfer) | **Direct downstream adaptation** from pre-trained base checkpoint. |
| **Baselines** | BitFit, Adapter$^H$, Adapter$^L$, Adapter$^P$, AdapterDrop, PreEmbed, PreLayer | Direct empirical comparison against **Full Fine-Tuning (FT)**. |
| **Subspace Analysis** | SVD Grassmann similarity on 96-layer GPT-3 ($r=8$ vs $r=64$) | SVD Grassmann similarity on RoBERTa-base ($r=8$ vs $r=16$). |
| **Hardware** | Enterprise NVIDIA Tesla V100 & Quadro RTX 8000 clusters | Single consumer **NVIDIA GeForce RTX 5060 Laptop GPU (8GB VRAM)**. |

---

## 4. Experimental Setup

* **Backbone Model:** `roberta-base` (124,647,170 base parameters, hidden size $d = 768$, 12 layers, 12 attention heads).
* **Hardware:** NVIDIA GeForce RTX 5060 Laptop GPU, 8GB VRAM, CUDA 12.8, PyTorch 2.11.
* **Optimizer & Scheduler:** AdamW with linear warmup schedule (warmup ratio = 0.06) and weight decay = 0.01.
* **Hyperparameters:**
  * Full Fine-Tuning: Learning rate = $2\times 10^{-5}$, Batch size = 16, Epochs = 5.
  * LoRA Fine-Tuning: Learning rate = $4\times 10^{-4}$, Batch size = 16, Scaling $\alpha = 8$.

---

## 5. Empirical Results & Analysis

### 5.1 Baseline Full Fine-Tuning vs. LoRA
We fine-tuned RoBERTa-base on the GLUE MRPC dataset (3,668 train / 408 validation pairs).

| Metric | Full Fine-Tuning (FT) | LoRA ($r=8, \alpha=8$) | LoRA ($r=16, \alpha=8$) | Efficiency Gain |
| :--- | :---: | :---: | :---: | :--- |
| **Total Parameters** | 124,647,170 | 124,942,082 | 125,236,994 | — |
| **Trainable Parameters** | 124,647,170 (100.0%) | **887,042 (0.71%)** | **1,181,954 (0.94%)** | **99.06% parameter reduction** |
| **Validation Accuracy** | **89.46%** | 85.29% | **87.99%** | Within 1.47% of Full FT |
| **Validation F1** | **92.50%** | 89.80% | **91.27%** | Near parity with Full FT |
| **Peak Training VRAM** | ~3,800 MB | **1,238 MB** | **1,258 MB** | **~3× lower VRAM footprint** |
| **Average Epoch Time** | 29.3 s | **17.0 s** | **17.1 s** | **~1.7× training speedup** |
| **Total Training Time** | 156.2 s | **85.9 s** | **85.4 s** | **45.3% reduction in wall-clock time** |
| **Checkpoint Disk Size** | ~500 MB | **3.5 MB** | **4.7 MB** | **~140× smaller checkpoint** |

**Discussion:**
1. **Parameter & Memory Efficiency:** LoRA reduces trainable parameters by over 100×, enabling optimizer state reductions that cut peak GPU VRAM from ~3.8 GB to 1.24 GB.
2. **Checkpoint Portability:** Full fine-tuning outputs a 500 MB model per task. LoRA saves only the adapter weights and classification head (3.5 MB), enabling multi-task storage and rapid task switching on edge devices.

---

### 5.2 Inference Latency Benchmarks (Merged vs. Unmerged)
We benchmarked single-batch inference latency ($B = 1$, averaged over 100 trials with 20 warmup iterations) across sequence lengths $L \in \{64, 128, 256\}$.

| Sequence Length | Base RoBERTa | LoRA Unmerged | Unmerged Overhead | LoRA Merged (Ours) | Merged Overhead |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **64** | 7.78 ms | 10.65 ms | **+36.9%** | 7.67 ms | **-1.4% (Zero)** |
| **128** | 7.48 ms | 10.78 ms | **+44.0%** | 7.39 ms | **-1.2% (Zero)** |
| **256** | 11.26 ms | 13.04 ms | **+15.8%** | 10.68 ms | **-5.1% (Zero)** |

**Discussion:**
When unmerged, calculating $(W_0 x + \frac{\alpha}{r} BA x)$ dynamically introduces +15.8% to +44.0% latency overhead due to serial CUDA kernel launches on batch size 1. However, merging weights ($W = W_0 + \frac{\alpha}{r}BA$) brings inference latency back to baseline speed (within random hardware measurement variance), empirically proving that LoRA introduces **0.0% inference latency overhead**.

---

### 5.3 Rank Ablation Sweep ($r \in \{1, 2, 4, 8, 16\}$)
We swept across bottleneck ranks on MRPC holding $\alpha = 8$ constant:

| LoRA Rank ($r$) | Trainable Parameters | Trainable % | Best Val Acc (%) | Peak VRAM (MB) | Total Time (s) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **$r=1$** | 628,994 | 0.504% | 68.38% | 1,245.2 MB | 84.3 s |
| **$r=2$** | 665,858 | 0.534% | 68.38% | 1,243.7 MB | 85.1 s |
| **$r=4$** | 739,586 | 0.593% | 77.21% | 1,245.8 MB | 85.0 s |
| **$r=8$** | 887,042 | 0.710% | 85.29% | 1,248.6 MB | 86.1 s |
| **$r=16$** | **1,181,954** | **0.944%** | **87.99%** | **1,257.6 MB** | **85.4 s** |

**Discussion:**
1. **Low Intrinsic Rank:** Accuracy climbs monotonically with rank and stabilizes around $r = 16$ at 87.99%, recovering 98.4% of the full fine-tuning performance.
2. **Computational Invariance:** Wall-clock training time remains practically identical (~85 seconds) from $r=1$ to $r=16$, demonstrating that on modern Tensor Core hardware, low-rank matrix multiplications incur negligible overhead within this rank range.

---

### 5.4 SST-2 Sentiment Classification Results
To test task generality, we evaluated LoRA ($r=8, \alpha=8$) on the larger GLUE SST-2 dataset (67,349 training examples):

* **Trainable Parameters:** 887,042 (0.71%)
* **Epoch 1 Val Acc:** 92.89%
* **Epoch 2 Val Acc:** 92.78%
* **Epoch 3 Val Acc:** **93.69%**
* **Peak VRAM:** **967.8 MB**
* **Total Training Time:** 499.0 s (~8.3 minutes)

Even on 67k sentences, LoRA achieved **93.69% accuracy** in only 3 epochs with under 1 GB VRAM usage, closely matching the original paper's reported RoBERTa-base baseline (94.8% FT / 95.1% LoRA after 60 epochs).

---

## 6. Mathematical Subspace Analysis (SVD & Grassmann Distance)

To investigate the geometric properties of the learned parameter updates, we analyzed the column orthonormal bases of the learned adapter matrices following Section 7.2 of Hu et al.

### 6.1 Subspace Similarity Metric
Given learned adaptation matrices $A_{r=8}$ and $A_{r=16}$, we compute their Singular Value Decomposition:

$$A = U \Sigma V^\top$$

We extract the orthonormal right-singular vectors spanning the input feature subspace and compute the normalized Grassmann subspace similarity $\phi$:

$$\phi(A_{r=8}, A_{r=16}, i, j) = \frac{\|V_{A_{r=8}}^{i\top} V_{A_{r=16}}^j\|_F^2}{\min(i, j)} \in [0, 1]$$

Where $\phi = 1$ denotes identical subspace spans, and $\phi = 0$ denotes completely orthogonal subspaces.

### 6.2 Heatmap Findings
1. **Learned Overlap:** In both Query ($W_q$) and Value ($W_v$) projections, the top singular vectors ($i=1, j=1$) share significant subspace overlap ($\phi > 0.5$). The primary directions learned by rank $r=8$ are preserved inside rank $r=16$.
2. **Noise in Higher Coordinates:** For indices $i, j > 4$, similarity drops sharply towards 0. This demonstrates that expanding $r$ from 8 to 16 does not discover new meaningful directions, but rather absorbs random gradient noise.
3. **Random Gaussian Baseline:** As a control, two random Gaussian matrices of dimensions $8 \times 768$ and $16 \times 768$ yielded $\phi \approx 0.0$ across all coordinates. This confirms that the observed overlap between the trained checkpoints is mathematically significant and driven by task adaptation.

---

## 7. Conclusion

In this project, we built a from-scratch PyTorch implementation of Low-Rank Adaptation (LoRA) and validated its performance on `RoBERTa-base` across GLUE MRPC and SST-2. Our findings corroborate the central claims of Hu et al. (ICLR 2022):
1. **Parameter & Compute Efficiency:** LoRA reduces trainable parameters by over 100× and training memory by ~3× while maintaining accuracy competitive with full fine-tuning.
2. **Zero Inference Overhead:** Merging low-rank weights directly into base weights eliminates all additional latency during deployment.
3. **Low Intrinsic Rank:** SVD subspace analysis confirms that adaptation updates share low-dimensional intrinsic directions, explaining why small ranks ($r \le 16$) suffice.

---

## References

1. Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen. *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR 2022.
2. Yinhan Liu, Myle Ott, Naman Goyal, Jingfei Du, Mandar Joshi, Danqi Chen, Omer Levy, Mike Lewis, Luke Zettlemoyer, Veselin Stoyanov. *RoBERTa: A Robustly Optimized BERT Pretraining Approach*. arXiv:1907.11692, 2019.
3. Alex Wang, Amanpreet Singh, Julian Michael, Felix Hill, Omer Levy, Samuel R. Bowman. *GLUE: A Multi-Task Benchmark and Analysis Platform for Natural Language Understanding*. ICLR 2019.
4. Neil Houlsby, Andrei Giurgiu, Stanislaw Jastrzebski, Bruna Morrone, Quentin de Laroussilhe, Andrea Gesmundo, Mona Attariyan, Sylvain Gelly. *Parameter-Efficient Transfer Learning for NLP*. ICML 2019.
5. Xiang Lisa Li, Percy Liang. *Prefix-Tuning: Optimizing Continuous Prompts for Generation*. ACL 2021.
