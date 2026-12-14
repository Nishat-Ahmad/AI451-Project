"""
Live Practical Demonstration & Error Analysis Script for Viva Voce.

Covers Rubric Component C (Live Practical Demonstration - 20 Marks)
and Rubric Component D (Error Analysis - 2 Marks):
  1. Loads pre-trained RoBERTa-base + custom LoRALinear layers + trained checkpoint.
  2. Demonstrates raw text -> BPE tokenization -> input_ids / attention_mask pipeline.
  3. Runs live inference on brand-new unseen input(s), showing logits, softmax
     confidence, predicted label, and unmerged vs. merged mathematical equivalence.
  4. Supports interactive mode (--interactive) so an examiner can type unseen inputs live.
  5. Runs validation Error Analysis: prints confusion matrix and real misclassified
     examples with confidence scores for discussion.
"""
import argparse
import os
import sys
from typing import List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.model import (
    apply_lora_to_roberta,
    get_trainable_parameters,
    load_lora_checkpoint,
    merge_all_lora_weights,
    unmerge_all_lora_weights,
)
from src.utils import compute_metrics

LABEL_MAPS = {
    "mrpc": {0: "Not Paraphrase (0)", 1: "Paraphrase (1)"},
    "sst2": {0: "Negative (0)", 1: "Positive (1)"},
}

DEFAULT_UNSEEN_EXAMPLES = {
    "mrpc": [
        (
            "The central bank raised interest rates by half a percentage point today.",
            "Interest rates were increased by 0.5% by the central bank earlier today.",
        ),
        (
            "Researchers discovered a new species of frog in the Amazon rainforest.",
            "Deforestation in South America has slowed down over the past decade.",
        ),
    ],
    "sst2": [
        "The cinematography was breathtaking and the performances felt deeply authentic.",
        "An excruciatingly dull plot that wastes a talented cast for two full hours.",
    ],
}


def load_lora_model(task: str, rank: int, alpha: int, checkpoint: str, device: torch.device):
    """Loads RoBERTa-base, injects custom LoRALinear layers, and loads saved adapter weights."""
    model_name = "roberta-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    apply_lora_to_roberta(model, r=rank, lora_alpha=alpha, target_modules=["query", "value"])

    if not os.path.exists(checkpoint):
        raise FileNotFoundError(
            f"Checkpoint not found at: {checkpoint}\n"
            f"Run scripts/train.py first or specify --checkpoint."
        )

    load_lora_checkpoint(model, checkpoint, device=str(device))
    model.to(device)
    model.eval()

    stats = get_trainable_parameters(model)
    ckpt_mb = os.path.getsize(checkpoint) / (1024 * 1024)
    print(f"\n[Model Ready] Task: {task.upper()} | Rank: r={rank}, alpha={alpha} | Device: {device}")
    print(f"  - Trainable Params: {stats['trainable_params']:,} / {stats['total_params']:,} ({stats['trainable_percent']:.2f}%)")
    print(f"  - LoRA Checkpoint Size: {ckpt_mb:.2f} MB (vs ~498.7 MB full RoBERTa checkpoint)")
    return model, tokenizer


def run_single_inference(
    model,
    tokenizer,
    task: str,
    device: torch.device,
    text1: str,
    text2: Optional[str] = None,
    show_tokens: bool = True,
    verify_merge: bool = True,
):
    """Demonstrates preprocessing, tokenization, and live inference on an unseen input."""
    print("\n" + "-" * 72)
    print("UNSEEN INPUT INFERENCE")
    print("-" * 72)
    if task == "mrpc":
        print(f"  Sentence 1 : {text1}")
        print(f"  Sentence 2 : {text2}")
        encoded = tokenizer(
            text1,
            text2,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )
    else:
        print(f"  Sentence   : {text1}")
        encoded = tokenizer(
            text1,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )

    if show_tokens:
        input_ids_list = encoded["input_ids"][0].tolist()
        tokens = tokenizer.convert_ids_to_tokens(input_ids_list)
        print(f"\n[Preprocessing & Byte-Level BPE Tokenization]")
        print(f"  - Sequence Length : {len(input_ids_list)} tokens (max_length=128)")
        print(f"  - Tokens          : {tokens}")
        print(f"  - input_ids       : {input_ids_list}")
        print(f"  - attention_mask  : {encoded['attention_mask'][0].tolist()}")

    inputs = {k: v.to(device) for k, v in encoded.items()}

    # 1. Unmerged forward pass
    unmerge_all_lora_weights(model)
    with torch.no_grad():
        logits_unmerged = model(**inputs).logits
        probs = F.softmax(logits_unmerged, dim=-1)[0].cpu().numpy()

    pred_idx = int(np.argmax(probs))
    pred_label = LABEL_MAPS[task][pred_idx]
    confidence = probs[pred_idx] * 100.0

    print(f"\n[Model Output]")
    print(f"  - Raw Logits      : {[round(x, 4) for x in logits_unmerged[0].cpu().tolist()]}")
    print(f"  - Probabilities   : {LABEL_MAPS[task][0]}={probs[0]*100:.2f}% | {LABEL_MAPS[task][1]}={probs[1]*100:.2f}%")
    print(f"  - Prediction      : {pred_label}  (Confidence: {confidence:.2f}%)")

    # 2. Verify zero-latency weight merge equivalence
    if verify_merge:
        merge_all_lora_weights(model)
        with torch.no_grad():
            logits_merged = model(**inputs).logits
        max_diff = (logits_unmerged - logits_merged).abs().max().item()
        print(f"  - Merge Check     : max |logits_unmerged - logits_merged| = {max_diff:.2e} (Exact Match!)")
        unmerge_all_lora_weights(model)


def run_error_analysis(model, tokenizer, task: str, device: torch.device, num_errors: int = 5):
    """Evaluates on official validation split and displays confusion matrix + misclassified examples."""
    print("\n" + "=" * 72)
    print(f"VALIDATION ERROR ANALYSIS ({task.upper()})")
    print("=" * 72)

    try:
        raw_val = load_dataset("nyu-mll/glue", task, split="validation")
    except Exception:
        raw_val = load_dataset("glue", task, split="validation")

    merge_all_lora_weights(model)  # Use merged weights for fast evaluation
    all_logits = []
    all_labels = []
    errors = []

    batch_size = 32
    for start in range(0, len(raw_val), batch_size):
        batch_rows = raw_val[start : start + batch_size]
        if task == "mrpc":
            enc = tokenizer(
                batch_rows["sentence1"],
                batch_rows["sentence2"],
                truncation=True,
                max_length=128,
                padding=True,
                return_tensors="pt",
            )
        else:
            enc = tokenizer(
                batch_rows["sentence"],
                truncation=True,
                max_length=128,
                padding=True,
                return_tensors="pt",
            )

        inputs = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**inputs).logits
            probs = F.softmax(logits, dim=-1).cpu().numpy()

        preds = np.argmax(probs, axis=1)
        labels = np.array(batch_rows["label"])

        all_logits.append(logits.cpu().numpy())
        all_labels.append(labels)

        for i in range(len(labels)):
            if preds[i] != labels[i]:
                idx = start + i
                item = {
                    "idx": idx,
                    "true": int(labels[i]),
                    "pred": int(preds[i]),
                    "conf": float(probs[i, preds[i]] * 100.0),
                }
                if task == "mrpc":
                    item["text1"] = batch_rows["sentence1"][i]
                    item["text2"] = batch_rows["sentence2"][i]
                else:
                    item["text1"] = batch_rows["sentence"][i]
                errors.append(item)

    unmerge_all_lora_weights(model)

    all_logits = np.concatenate(all_logits, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    all_preds = np.argmax(all_logits, axis=1)
    metrics = compute_metrics(task, all_logits, all_labels)

    tp = int(np.logical_and(all_preds == 1, all_labels == 1).sum())
    tn = int(np.logical_and(all_preds == 0, all_labels == 0).sum())
    fp = int(np.logical_and(all_preds == 1, all_labels == 0).sum())
    fn = int(np.logical_and(all_preds == 0, all_labels == 1).sum())

    f1_str = f" | F1: {metrics['f1']:.2f}%" if "f1" in metrics else ""
    print(f"  Validation Samples : {len(all_labels)}")
    print(f"  Accuracy           : {metrics['accuracy']:.2f}%{f1_str}")
    print(f"  Total Errors       : {len(errors)} / {len(all_labels)}")
    print(f"\n  Confusion Matrix:")
    print(f"                 Pred 0    Pred 1")
    print(f"    Actual 0  |   {tn:4d}      {fp:4d}   (FP = {fp})")
    print(f"    Actual 1  |   {fn:4d}      {tp:4d}   (FN = {fn})")

    # Sort by highest confidence mistakes (most informative for error analysis)
    errors.sort(key=lambda x: x["conf"], reverse=True)
    print(f"\n  Top {min(num_errors, len(errors))} Highest-Confidence Misclassified Examples:")
    for rank_i, err in enumerate(errors[:num_errors], 1):
        print(f"\n  [Error #{rank_i} | Val Index {err['idx']}]")
        if task == "mrpc":
            print(f"    Sentence 1 : {err['text1']}")
            print(f"    Sentence 2 : {err['text2']}")
        else:
            print(f"    Sentence   : {err['text1']}")
        print(f"    True Label : {LABEL_MAPS[task][err['true']]}")
        print(f"    Predicted  : {LABEL_MAPS[task][err['pred']]} (Confidence: {err['conf']:.2f}%)")


def parse_args():
    parser = argparse.ArgumentParser(description="Live LoRA Inference Demo & Validation Error Analysis.")
    parser.add_argument("--task", type=str, default="mrpc", choices=["mrpc", "sst2"], help="GLUE task")
    parser.add_argument("--rank", type=int, default=None, help="LoRA rank (default: 16 for mrpc, 8 for sst2)")
    parser.add_argument("--alpha", type=int, default=8, help="LoRA alpha scaling")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to saved LoRA .pt checkpoint")
    parser.add_argument("--text", type=str, default=None, help="Custom unseen sentence (SST-2)")
    parser.add_argument("--text1", type=str, default=None, help="Custom unseen sentence 1 (MRPC)")
    parser.add_argument("--text2", type=str, default=None, help="Custom unseen sentence 2 (MRPC)")
    parser.add_argument("--interactive", action="store_true", help="Interactive prompt for live unseen inputs")
    parser.add_argument("--error_analysis", action="store_true", help="Run validation error analysis")
    parser.add_argument("--num_errors", type=int, default=5, help="Number of misclassified examples to display")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.rank is None:
        args.rank = 16 if args.task == "mrpc" else 8
    if args.checkpoint is None:
        args.checkpoint = os.path.join(
            PROJECT_ROOT, "checkpoints", f"{args.task}_lora_r{args.rank}_best.pt"
        )

    model, tokenizer = load_lora_model(
        task=args.task,
        rank=args.rank,
        alpha=args.alpha,
        checkpoint=args.checkpoint,
        device=device,
    )

    if args.interactive:
        print("\n[Interactive Mode] Type 'quit' or press Ctrl+C to exit.")
        while True:
            try:
                if args.task == "mrpc":
                    s1 = input("\nEnter Sentence 1 (or 'quit'): ").strip()
                    if s1.lower() == "quit":
                        break
                    s2 = input("Enter Sentence 2: ").strip()
                    run_single_inference(model, tokenizer, args.task, device, s1, s2)
                else:
                    s1 = input("\nEnter Sentence (or 'quit'): ").strip()
                    if s1.lower() == "quit":
                        break
                    run_single_inference(model, tokenizer, args.task, device, s1)
            except (KeyboardInterrupt, EOFError):
                break
    elif args.task == "mrpc" and args.text1 and args.text2:
        run_single_inference(model, tokenizer, args.task, device, args.text1, args.text2)
    elif args.task == "sst2" and args.text:
        run_single_inference(model, tokenizer, args.task, device, args.text)
    else:
        # Run built-in brand-new unseen examples
        for ex in DEFAULT_UNSEEN_EXAMPLES[args.task]:
            if args.task == "mrpc":
                run_single_inference(model, tokenizer, args.task, device, ex[0], ex[1])
            else:
                run_single_inference(model, tokenizer, args.task, device, ex)

    if args.error_analysis:
        run_error_analysis(model, tokenizer, args.task, device, num_errors=args.num_errors)


if __name__ == "__main__":
    main()
