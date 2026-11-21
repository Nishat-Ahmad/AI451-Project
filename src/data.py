"""
GLUE Dataset loading, preprocessing, tokenization, and DataLoader creation.
Supports MRPC and SST-2 as specified in the project proposal.
"""
from typing import Dict, Tuple
from datasets import load_dataset
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, DataCollatorWithPadding


def get_glue_dataloaders(
    task_name: str = "mrpc",
    model_name: str = "roberta-base",
    max_seq_length: int = 128,
    train_batch_size: int = 16,
    eval_batch_size: int = 32,
) -> Tuple[DataLoader, DataLoader, Dict]:
    """
    Loads and tokenizes GLUE dataset (MRPC or SST-2), returning:
    (train_dataloader, eval_dataloader, task_info)
    """
    task_name = task_name.lower()
    assert task_name in ["mrpc", "sst2"], f"Unsupported task: {task_name}. Choose 'mrpc' or 'sst2'."

    print(f"[Data] Loading GLUE task: {task_name.upper()}...")
    try:
        raw_datasets = load_dataset("nyu-mll/glue", task_name)
    except Exception:
        raw_datasets = load_dataset("glue", task_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    sentence1_key, sentence2_key = {
        "mrpc": ("sentence1", "sentence2"),
        "sst2": ("sentence", None),
    }[task_name]

    def preprocess_function(examples):
        if sentence2_key is None:
            return tokenizer(
                examples[sentence1_key],
                truncation=True,
                max_length=max_seq_length,
            )
        return tokenizer(
            examples[sentence1_key],
            examples[sentence2_key],
            truncation=True,
            max_length=max_seq_length,
        )

    # Columns to remove are raw text/index columns, preserving labels
    columns_to_remove = [col for col in raw_datasets["train"].column_names if col not in ["label", "labels"]]

    # Tokenize dataset
    tokenized_datasets = raw_datasets.map(
        preprocess_function,
        batched=True,
        remove_columns=columns_to_remove,
    )

    # Rename label to labels if necessary
    if "label" in tokenized_datasets["train"].column_names:
        tokenized_datasets = tokenized_datasets.rename_column("label", "labels")

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    train_dataloader = DataLoader(
        tokenized_datasets["train"],
        shuffle=True,
        collate_fn=data_collator,
        batch_size=train_batch_size,
    )

    eval_dataloader = DataLoader(
        tokenized_datasets["validation"],
        shuffle=False,
        collate_fn=data_collator,
        batch_size=eval_batch_size,
    )

    task_info = {
        "task_name": task_name,
        "num_labels": 2,
        "num_train_samples": len(tokenized_datasets["train"]),
        "num_val_samples": len(tokenized_datasets["validation"]),
        "tokenizer": tokenizer,
    }

    print(f"[Data] Loaded {task_info['num_train_samples']} train, {task_info['num_val_samples']} val samples.")
    return train_dataloader, eval_dataloader, task_info
