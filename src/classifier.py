import os
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from sklearn.metrics import accuracy_score, f1_score, classification_report
from src.config_loader import DEVICE


class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro"),
    }


def finetune_and_evaluate(
    model_key, train_texts, train_labels, test_texts, test_labels, cfg
):
    model_cfg = cfg["training"]["models"][model_key]
    model_name = model_cfg["model_name"]
    label_name = model_cfg["label_name"]
    results_dir = cfg["paths"]["results_dir"]
    max_len = cfg["project"]["max_len"]
    target_names = cfg["dataset"]["target_names"]

    print(f"\n{'=' * 60}\nTraining: {label_name} ({model_name})\n{'=' * 60}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(target_names), ignore_mismatched_sizes=True
    )

    train_ds = SentimentDataset(train_texts, train_labels, tokenizer, max_len=max_len)
    test_ds = SentimentDataset(test_texts, test_labels, tokenizer, max_len=max_len)

    training_args = TrainingArguments(
        output_dir=os.path.join(results_dir, f"checkpoints_{model_key}"),
        num_train_epochs=cfg["training"]["epochs"],
        per_device_train_batch_size=cfg["training"]["batch_size"],
        per_device_eval_batch_size=cfg["training"]["batch_size"],
        warmup_steps=cfg["training"]["warmup_steps"],
        weight_decay=cfg["training"]["weight_decay"],
        logging_dir=os.path.join(results_dir, "logs"),
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="no",
        load_best_model_at_end=False,
        report_to="none",
        fp16=(DEVICE == "cuda"),
        seed=cfg["project"]["seed"],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    results = trainer.evaluate()

    preds = trainer.predict(test_ds)
    y_pred = np.argmax(preds.predictions, axis=-1)
    print(f"\nClassification Report — {label_name}:")
    print(classification_report(test_labels, y_pred, target_names=target_names))

    return {
        "model": label_name,
        "accuracy": round(results["eval_accuracy"], 4),
        "macro_f1": round(results["eval_macro_f1"], 4),
        "y_pred": y_pred.tolist(),
    }