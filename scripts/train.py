"""
Training script comparing LoRA vs. Full Fine-Tuning on GLUE tasks (MRPC & SST-2).
Implements AdamW optimizer, linear learning rate schedule with warmup,
peak VRAM tracking, and metric logging.
"""
import argparse
import json
import os
import sys
import time

# Ensure project root is in sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.optim import AdamW
from transformers import (
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)

from src.data import get_glue_dataloaders
from src.model import (
    apply_lora_to_roberta,
    get_trainable_parameters,
    save_lora_checkpoint,
)
from src.utils import VRAMTracker, compute_metrics, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train RoBERTa with LoRA or Full Fine-Tuning.")
    parser.add_argument("--task", type=str, default="mrpc", choices=["mrpc", "sst2"], help="GLUE task")
    parser.add_argument("--mode", type=str, default="lora", choices=["lora", "full"], help="Training mode")
    parser.add_argument("--model_name", type=str, default="roberta-base", help="Model name or path")
    parser.add_argument("--rank", type=int, default=8, help="LoRA rank r")
    parser.add_argument("--alpha", type=int, default=8, help="LoRA scaling alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.0, help="LoRA dropout probability")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Training batch size")
    parser.add_argument("--eval_batch_size", type=int, default=32, help="Evaluation batch size")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate (default: 4e-4 for lora, 2e-5 for full)")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--warmup_ratio", type=float, default=0.06, help="Warmup ratio")
    parser.add_argument("--max_seq_length", type=int, default=128, help="Max sequence length")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output_dir", type=str, default=os.path.join(PROJECT_ROOT, "checkpoints"), help="Checkpoints dir")
    parser.add_argument("--results_dir", type=str, default=os.path.join(PROJECT_ROOT, "results"), help="Results output dir")
    parser.add_argument("--save_name", type=str, default=None, help="Custom filename prefix for saving")
    return parser.parse_args()


def train():
    args = parse_args()
    set_seed(args.seed)

    # Resolve learning rate defaults matching the paper
    if args.lr is None:
        args.lr = 4e-4 if args.mode == "lora" else 2e-5

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n========================================================")
    print(f"Task: {args.task.upper()} | Mode: {args.mode.upper()} | Device: {device}")
    if args.mode == "lora":
        print(f"LoRA Config: r={args.rank}, alpha={args.alpha}, dropout={args.lora_dropout}")
    print(f"Learning Rate: {args.lr} | Epochs: {args.epochs} | Batch Size: {args.batch_size}")
    print(f"========================================================\n")

    # 1. Load Data
    train_loader, eval_loader, task_info = get_glue_dataloaders(
        task_name=args.task,
        model_name=args.model_name,
        max_seq_length=args.max_seq_length,
        train_batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
    )

    # 2. Load Model
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=task_info["num_labels"],
    )

    if args.mode == "lora":
        model = apply_lora_to_roberta(
            model=model,
            r=args.rank,
            lora_alpha=args.alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["query", "value"],
        )

    model.to(device)

    # Parameter Stats
    param_stats = get_trainable_parameters(model)
    print(f"\nModel Parameter Summary:")
    print(f"  - Total Parameters:     {param_stats['total_params']:,}")
    print(f"  - Trainable Parameters: {param_stats['trainable_params']:,} ({param_stats['trainable_percent']:.2f}%)")
    print(f"  - Parameter Reduction:  {param_stats['reduction_ratio']:.1f}x\n")

    # 3. Optimizer & LR Scheduler
    # Only optimize parameters with requires_grad=True
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    # 4. Training Loop with Profiling
    history = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_f1": [],
        "epoch_time_sec": [],
        "peak_vram_mb": 0.0,
    }

    best_val_acc = 0.0
    run_prefix = args.save_name or f"{args.task}_{args.mode}_r{args.rank if args.mode == 'lora' else 'full'}"
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    with VRAMTracker(device) as vram_tracker:
        total_start_time = time.time()

        for epoch in range(1, args.epochs + 1):
            epoch_start = time.time()
            model.train()
            total_train_loss = 0.0

            for step, batch in enumerate(train_loader):
                batch = {k: v.to(device) for k, v in batch.items()}
                optimizer.zero_grad()

                outputs = model(**batch)
                loss = outputs.loss
                loss.backward()

                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()

                total_train_loss += loss.item()

            avg_train_loss = total_train_loss / len(train_loader)

            # Evaluation
            model.eval()
            total_val_loss = 0.0
            all_preds = []
            all_labels = []

            with torch.no_grad():
                for batch in eval_loader:
                    batch = {k: v.to(device) for k, v in batch.items()}
                    outputs = model(**batch)
                    total_val_loss += outputs.loss.item()

                    logits = outputs.logits.detach().cpu().numpy()
                    labels = batch["labels"].detach().cpu().numpy()
                    all_preds.append(logits)
                    all_labels.append(labels)

            avg_val_loss = total_val_loss / len(eval_loader)
            all_preds = np.concatenate(all_preds, axis=0)
            all_labels = np.concatenate(all_labels, axis=0)
            metrics = compute_metrics(args.task, all_preds, all_labels)

            epoch_time = time.time() - epoch_start
            history["train_loss"].append(avg_train_loss)
            history["val_loss"].append(avg_val_loss)
            history["val_accuracy"].append(metrics["accuracy"])
            if "f1" in metrics:
                history["val_f1"].append(metrics["f1"])
            history["epoch_time_sec"].append(epoch_time)

            f1_str = f" | Val F1: {metrics['f1']:.2f}%" if "f1" in metrics else ""
            print(f"Epoch {epoch:02d}/{args.epochs:02d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {metrics['accuracy']:.2f}%{f1_str} | Time: {epoch_time:.1f}s")

            # Save best checkpoint
            if metrics["accuracy"] > best_val_acc:
                best_val_acc = metrics["accuracy"]
                best_path = os.path.join(args.output_dir, f"{run_prefix}_best.pt")
                if args.mode == "lora":
                    save_lora_checkpoint(model, best_path)
                else:
                    torch.save(model.state_dict(), best_path)

        history["peak_vram_mb"] = vram_tracker.get_peak_mb()
        history["total_time_sec"] = time.time() - total_start_time

    print(f"\nTraining Complete!")
    print(f"  - Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"  - Peak VRAM Consumption:    {history['peak_vram_mb']:.1f} MB")
    print(f"  - Total Elapsed Time:       {history['total_time_sec']:.1f} s")

    # 5. Save Results JSON
    result_data = {
        "args": vars(args),
        "param_stats": param_stats,
        "best_val_accuracy": best_val_acc,
        "history": history,
    }
    json_path = os.path.join(args.results_dir, f"{run_prefix}_results.json")
    with open(json_path, "w") as f:
        json.dump(result_data, f, indent=2)
    print(f"Saved results summary to {json_path}")

    # 6. Plot Learning Curves
    epochs_range = range(1, args.epochs + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(epochs_range, history["train_loss"], label="Train Loss", marker="o")
    ax1.plot(epochs_range, history["val_loss"], label="Val Loss", marker="s")
    ax1.set_title(f"{args.task.upper()} ({args.mode.upper()}) - Cross Entropy Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.6)

    ax2.plot(epochs_range, history["val_accuracy"], label="Val Accuracy", color="green", marker="^")
    if history["val_f1"]:
        ax2.plot(epochs_range, history["val_f1"], label="Val F1", color="orange", marker="d")
    ax2.set_title(f"{args.task.upper()} ({args.mode.upper()}) - Validation Metrics")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Percentage (%)")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.6)

    plot_path = os.path.join(args.results_dir, f"{run_prefix}_curves.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Saved learning curves plot to {plot_path}\n")


if __name__ == "__main__":
    train()
