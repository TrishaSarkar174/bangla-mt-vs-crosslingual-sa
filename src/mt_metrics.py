import os
import pandas as pd
import evaluate
from bert_score import score as bert_score_fn
from src.config_loader import DEVICE


def evaluate_mt_quality(opus_translations, nllb_translations, google_translations, cfg):
    results_dir = cfg["paths"]["results_dir"]
    bleu_metric = evaluate.load("sacrebleu")
    chrf_metric = evaluate.load("chrf")
    references = [[t] for t in google_translations]

    bleu_opus = bleu_metric.compute(predictions=opus_translations, references=references)["score"]
    bleu_nllb = bleu_metric.compute(predictions=nllb_translations, references=references)["score"]

    chrf_opus = chrf_metric.compute(predictions=opus_translations, references=references)["score"]
    chrf_nllb = chrf_metric.compute(predictions=nllb_translations, references=references)["score"]

    print("Computing BERTScore...")
    _, _, F_opus = bert_score_fn(
        opus_translations, google_translations, lang="en", verbose=False, device=DEVICE, batch_size=32
    )
    _, _, F_nllb = bert_score_fn(
        nllb_translations, google_translations, lang="en", verbose=False, device=DEVICE, batch_size=32
    )

    mt_quality = pd.DataFrame(
        {
            "MT System": ["Helsinki-OPUS", "NLLB-200", "Google Translate (ref)"],
            "BLEU": [round(bleu_opus, 2), round(bleu_nllb, 2), 100.0],
            "chrF": [round(chrf_opus, 2), round(chrf_nllb, 2), 100.0],
            "BERTScore": [round(F_opus.mean().item(), 4), round(F_nllb.mean().item(), 4), 1.0],
        }
    )

    print("\nMT Quality Scores:")
    print(mt_quality.to_string(index=False))
    mt_quality.to_csv(os.path.join(results_dir, "mt_quality_scores.csv"), index=False)
    return mt_quality