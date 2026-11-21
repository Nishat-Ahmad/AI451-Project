"""
Inference Latency Benchmark:
Compares single-batch inference latency across:
1. Base Pre-trained RoBERTa
2. LoRA Unmerged (dynamic computation of W_0 x + (alpha/r) B A x)
3. LoRA Merged (zero-latency weight absorption: W = W_0 + (alpha/r) B A)

Confirms the key claim of Hu et al. (ICLR 2022): Merged LoRA introduces 0 additional latency.
"""
import argparse
import os
import sys
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Ensure project root is in sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.model import apply_lora_to_roberta, merge_all_lora_weights, unmerge_all_lora_weights


def benchmark_latency():
    parser = argparse.ArgumentParser(description="Benchmark LoRA inference latency.")
    parser.add_argument("--model_name", type=str, default="roberta-base")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--seq_lengths", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--num_trials", type=int, default=100)
    parser.add_argument("--warmup_trials", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=1)  # Online inference setting
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n========================================================")
    print(f"Inference Latency Benchmark (Device: {device})")
    print(f"Batch Size: {args.batch_size} | Trials: {args.num_trials} (Warmup: {args.warmup_trials})")
    print(f"========================================================\n")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    results = []

    for seq_len in args.seq_lengths:
        print(f"\n---> Benchmarking Sequence Length = {seq_len}...")

        # Create dummy input batch of exact sequence length
        dummy_input_ids = torch.randint(100, 2000, (args.batch_size, seq_len), device=device)
        dummy_attention_mask = torch.ones((args.batch_size, seq_len), device=device)
        inputs = {"input_ids": dummy_input_ids, "attention_mask": dummy_attention_mask}

        # ----------------------------------------------------
        # 1. Base Model (No LoRA)
        # ----------------------------------------------------
        base_model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2).to(device)
        base_model.eval()

        # Warmup
        with torch.no_grad():
            for _ in range(args.warmup_trials):
                _ = base_model(**inputs)
            if device.type == "cuda":
                torch.cuda.synchronize()

            # Timed trials
            start = time.perf_counter()
            for _ in range(args.num_trials):
                _ = base_model(**inputs)
            if device.type == "cuda":
                torch.cuda.synchronize()
            base_latency_ms = ((time.perf_counter() - start) / args.num_trials) * 1000

        del base_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # ----------------------------------------------------
        # 2. LoRA Model (Unmerged)
        # ----------------------------------------------------
        lora_model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2)
        apply_lora_to_roberta(lora_model, r=args.rank, lora_alpha=args.rank)
        lora_model.to(device)
        lora_model.eval()

        with torch.no_grad():
            for _ in range(args.warmup_trials):
                _ = lora_model(**inputs)
            if device.type == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()
            for _ in range(args.num_trials):
                _ = lora_model(**inputs)
            if device.type == "cuda":
                torch.cuda.synchronize()
            unmerged_latency_ms = ((time.perf_counter() - start) / args.num_trials) * 1000

        # ----------------------------------------------------
        # 3. LoRA Model (Merged: W = W_0 + BA)
        # ----------------------------------------------------
        merge_all_lora_weights(lora_model)

        with torch.no_grad():
            for _ in range(args.warmup_trials):
                _ = lora_model(**inputs)
            if device.type == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()
            for _ in range(args.num_trials):
                _ = lora_model(**inputs)
            if device.type == "cuda":
                torch.cuda.synchronize()
            merged_latency_ms = ((time.perf_counter() - start) / args.num_trials) * 1000

        del lora_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        overhead_unmerged = ((unmerged_latency_ms - base_latency_ms) / base_latency_ms) * 100
        overhead_merged = ((merged_latency_ms - base_latency_ms) / base_latency_ms) * 100

        results.append({
            "Seq Length": seq_len,
            "Base (ms)": round(base_latency_ms, 2),
            "LoRA Unmerged (ms)": round(unmerged_latency_ms, 2),
            "Unmerged Overhead (%)": f"+{overhead_unmerged:.1f}%",
            "LoRA Merged (ms)": round(merged_latency_ms, 2),
            "Merged Overhead (%)": f"{overhead_merged:+.1f}%",
        })

    df = pd.DataFrame(results)
    results_dir = os.path.join(PROJECT_ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, "latency_benchmark_summary.csv")
    df.to_csv(csv_path, index=False)

    print("\n========================================================")
    print("LATENCY BENCHMARK RESULTS (Single Batch Inference):")
    print("========================================================")
    print(df.to_string(index=False))
    print(f"\nSummary table saved to {csv_path}")

    # Plot Bar Chart
    seq_labels = [f"Seq {row['Seq Length']}" for _, row in df.iterrows()]
    x = np.arange(len(seq_labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width, df["Base (ms)"], width, label="Base RoBERTa", color="#4C72B0")
    ax.bar(x, df["LoRA Unmerged (ms)"], width, label="LoRA Unmerged", color="#DD8452")
    ax.bar(x + width, df["LoRA Merged (ms)"], width, label="LoRA Merged (Ours)", color="#55A868")

    ax.set_ylabel("Inference Latency (ms)", fontsize=11, fontweight="bold")
    ax.set_title("Single-Batch Inference Latency Comparison (Batch Size = 1)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(seq_labels, fontsize=10)
    ax.legend(fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.6)

    fig.tight_layout()
    plot_path = os.path.join(results_dir, "latency_benchmark_plot.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Latency plot saved to {plot_path}\n")


if __name__ == "__main__":
    benchmark_latency()
