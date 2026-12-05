import os
import sys
import pandas as pd

# Allow importing from src/ when running from root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config_loader import load_config, set_seeds
from src.data_loader import load_sentnob_data
from src.translator import translate_opus, translate_nllb, translate_google
from src.mt_metrics import evaluate_mt_quality
from src.classifier import finetune_and_evaluate
from src.visualizer import save_results_plots


def main():
    cfg = load_config("configs/config.yaml")
    set_seeds(cfg["project"]["seed"])

    data_dir = cfg["paths"]["data_dir"]
    results_dir = cfg["paths"]["results_dir"]

    # 1. Load Data
    sample_df, eval_df = load_sentnob_data(cfg)
    train_texts_bn = sample_df["text"].tolist()
    train_labels = sample_df["label"].tolist()
    eval_texts_bn = eval_df["text"].tolist()
    test_labels = eval_df["label"].tolist()

    # 2. Translate Test Set & save to data/
    eval_opus = translate_opus(eval_texts_bn, cfg)
    eval_nllb = translate_nllb(eval_texts_bn, cfg)
    eval_google = translate_google(eval_texts_bn, cfg)

    eval_df["text_opus"] = eval_opus
    eval_df["text_nllb"] = eval_nllb
    eval_df["text_google"] = eval_google
    eval_df.to_csv(os.path.join(data_dir, "translated_test_set.csv"), index=False)

    # 3. Compute MT Quality & save to results/
    evaluate_mt_quality(eval_opus, eval_nllb, eval_google, cfg)

    # 4. Translate Training Set for Approaches 3 & 4
    train_opus = translate_opus(train_texts_bn, cfg)
    train_nllb = translate_nllb(train_texts_bn, cfg)

    # 5. Run the 4 Sentiment Analysis Approaches
    results = [
        finetune_and_evaluate("banglabert", train_texts_bn, train_labels, eval_texts_bn, test_labels, cfg),
        finetune_and_evaluate("xlmr", train_texts_bn, train_labels, eval_texts_bn, test_labels, cfg),
        finetune_and_evaluate("mbert_opus", train_opus, train_labels, eval_opus, test_labels, cfg),
        finetune_and_evaluate("mbert_nllb", train_nllb, train_labels, eval_nllb, test_labels, cfg),
    ]

    # 6. Save Final Summary & Plots to results/
    summary_df = pd.DataFrame(results).drop(columns=["y_pred"])
    print("\nFinal SA Results:")
    print(summary_df.to_string(index=False))
    summary_df.to_csv(os.path.join(results_dir, "sa_comparison_results.csv"), index=False)

    save_results_plots(results, test_labels, cfg)


if __name__ == "__main__":
    main()