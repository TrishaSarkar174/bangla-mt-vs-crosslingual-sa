# Bangla MT vs. Cross-Lingual Sentiment Analysis

Benchmarking direct monolingual/multilingual transformers (`BanglaBERT`, `XLM-RoBERTa`) against translate-train/translate-test pipelines (`Helsinki-OPUS`, `NLLB-200` + `mBERT`) on the **SentNoB** dataset.

## Repository Structure
- `configs/` — YAML configuration for hyperparameters, models, and paths
- `data/` — Generated/translated dataset splits
- `notebooks/` — Original Google Colab exploratory notebook
- `results/` — Evaluation tables (`CSV`), confusion matrices, and comparison charts
- `scripts/` — CLI entrypoints to run the full pipeline
- `src/` — Modular Python source code

## Quickstart
```bash
pip install -r requirements.txt
python scripts/run_pipeline.py