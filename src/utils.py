# ── Install all required packages ──────────────────────────────────────────
# IMPORTANT: transformers and accelerate must be upgraded TOGETHER to avoid
# the "cannot import name 'clear_device_cache'" ImportError. We uninstall
# the old pinned versions first, then install compatible up-to-date ones.
!pip uninstall -y -q transformers accelerate peft
!pip install -q -U transformers accelerate
!pip install -q datasets evaluate sacrebleu bert-score sentencepiece
!pip install -q scikit-learn pandas matplotlib seaborn
!pip install -q googletrans-py
!pip install -q protobuf

print("✅ All packages installed successfully.")
print("⚠️  IMPORTANT: Now go to Runtime > Restart session, then continue\n"
      "    running from the NEXT cell onward (do not re-run this install cell).")


# ── Core imports ───────────────────────────────────────────────────────────
import os
import time
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    AutoModelForSeq2SeqLM, pipeline, Trainer, TrainingArguments
)
from datasets import load_dataset
import evaluate
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix
)

warnings.filterwarnings("ignore")

# Check GPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"✅ Device: {device}")
if device == "cuda":
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# Reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if device == "cuda":
    torch.cuda.manual_seed_all(SEED)

    