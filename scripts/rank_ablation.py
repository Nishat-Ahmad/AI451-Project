"""
Rank Ablation Experiment:
Sweeps LoRA ranks r in [1, 2, 4, 8, 16], recording validation accuracy,
trainable parameters %, and training time. Saves checkpoints for SVD subspace analysis.
"""
import argparse
import json
import os
import sys
import matplotlib.pyplot as plt
import pandas as pd

# Ensure project root is in sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.train import train, parse_args


def run_rank_ablation():
    parser = argparse.ArgumentParser(description="Sweep LoRA ranks.")
    parser.add_argument("--task", type=str, default="mrpc", choices=["mrpc", "sst2"])
    parser.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--alpha", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--seed", type=int, default=42)
    cli_args = parser.parse_args()

    results_dir = os.path.join(PROJECT_ROOT, "results")
    checkpoints_dir = os.path.join(PROJECT_ROOT, "checkpoints")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(checkpoints_dir, exist_ok=True)

    summary_records = []

    print(f"\n========================================================")
    print(f"Starting Rank Ablation Sweep on {cli_args.task.upper()}")
    print(f"Ranks to evaluate: {cli_args.ranks} | Alpha: {cli_args.alpha}")
    print(f"========================================================\n")

    for r in cli_args.ranks:
        save_name = f"{cli_args.task}_lora_r{r}"
        print(f"\n---> Running LoRA with rank r = {r} ...")

        # Mock sys.argv to reuse train() from scripts.train
        sys.argv = [
            "train.py",
            "--task", cli_args.task,
            "--mode", "lora",
            "--rank", str(r),
            "--alpha", str(cli_args.alpha),
            "--epochs", str(cli_args.epochs),
            "--batch_size", str(cli_args.batch_size),
            "--lr", str(cli_args.lr),
            "--seed", str(cli_args.seed),
            "--save_name", save_name,
            "--output_dir", checkpoints_dir,
            "--results_dir", results_dir,
        ]

        train()

        # Load generated results JSON
        json_file = os.path.join(results_dir, f"{save_name}_results.json")
        if os.path.exists(json_file):
            with open(json_file, "r") as f:
                data = json.load(f)

            summary_records.append({
                "Rank (r)": r,
                "Trainable Params": data["param_stats"]["trainable_params"],
                "Trainable %": round(data["param_stats"]["trainable_percent"], 3),
                "Best Val Acc (%)": round(data["best_val_accuracy"], 2),
                "Peak VRAM (MB)": round(data["history"]["peak_vram_mb"], 1),
                "Total Time (s)": round(data["history"]["total_time_sec"], 1),
            })

    # Save summary DataFrame
    df = pd.DataFrame(summary_records)
    csv_path = os.path.join(results_dir, f"{cli_args.task}_rank_ablation_summary.csv")
    df.to_csv(csv_path, index=False)

    print("\n========================================================")
    print("RANK ABLATION RESULTS SUMMARY:")
    print("========================================================")
    print(df.to_string(index=False))
    print(f"\nSummary table saved to {csv_path}")

    # Plot Rank vs. Accuracy and Trainable Parameters
    fig, ax1 = plt.subplots(figsize=(8, 5))

    color = "tab:blue"
    ax1.set_xlabel("LoRA Rank (r)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Best Validation Accuracy (%)", color=color, fontsize=11, fontweight="bold")
    ax1.plot(df["Rank (r)"], df["Best Val Acc (%)"], marker="o", color=color, linewidth=2, markersize=8)
    ax1.tick_params(axis="y", labelcolor=color)
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(cli_args.ranks)
    ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax1.grid(True, linestyle="--", alpha=0.6)

    ax2 = ax1.twinx()
    color = "tab:red"
    ax2.set_ylabel("Trainable Parameters Count", color=color, fontsize=11, fontweight="bold")
    ax2.plot(df["Rank (r)"], df["Trainable Params"], marker="s", color=color, linestyle="--", linewidth=2)
    ax2.tick_params(axis="y", labelcolor=color)

    plt.title(f"LoRA Rank Ablation on RoBERTa-base ({cli_args.task.upper()})", fontsize=12, fontweight="bold", pad=12)
    fig.tight_layout()

    plot_path = os.path.join(results_dir, f"{cli_args.task}_rank_ablation_plot.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Rank ablation plot saved to {plot_path}\n")


if __name__ == "__main__":
    run_rank_ablation()
