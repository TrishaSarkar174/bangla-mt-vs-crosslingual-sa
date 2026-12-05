import time
import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from googletrans import Translator
from src.config_loader import DEVICE


def translate_opus(texts, cfg):
    model_name = cfg["translation"]["opus_model"]
    batch_size = cfg["translation"]["opus_batch_size"]
    max_len = cfg["project"]["max_len"]

    print(f"Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(DEVICE)
    model.eval()

    translations = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Helsinki OPUS"):
        batch = texts[i : i + batch_size]
        inputs = tokenizer(
            batch, return_tensors="pt", padding=True, truncation=True, max_length=max_len
        ).to(DEVICE)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=max_len, num_beams=4)
        translations.extend(tokenizer.batch_decode(outputs, skip_special_tokens=True))
    return translations


def translate_nllb(texts, cfg):
    model_name = cfg["translation"]["nllb_model"]
    src_lang = cfg["translation"]["nllb_src_lang"]
    tgt_lang = cfg["translation"]["nllb_tgt_lang"]
    batch_size = cfg["translation"]["nllb_batch_size"]
    max_len = cfg["project"]["max_len"]

    print(f"Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(DEVICE)
    model.eval()

    forced_bos = tokenizer.convert_tokens_to_ids(tgt_lang)
    translations = []
    for i in tqdm(range(0, len(texts), batch_size), desc="NLLB-200"):
        batch = texts[i : i + batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
            src_lang=src_lang,
        ).to(DEVICE)
        with torch.no_grad():
            outputs = model.generate(
                **inputs, forced_bos_token_id=forced_bos, max_new_tokens=max_len, num_beams=4
            )
        translations.extend(tokenizer.batch_decode(outputs, skip_special_tokens=True))
    return translations


def translate_google(texts, cfg):
    delay = cfg["translation"]["google_delay"]
    max_retries = cfg["translation"]["google_max_retries"]

    translator = Translator()
    translations = []
    failed_count = 0

    for text in tqdm(texts, desc="Google Translate"):
        result = None
        for attempt in range(max_retries):
            try:
                res = translator.translate(text, src="bn", dest="en")
                if res is not None and res.text is not None and res.text.strip() != "":
                    result = res.text
                    break
                time.sleep(delay * (attempt + 1))
            except Exception:
                time.sleep(delay * (attempt + 1))

        if result is None:
            result = text
            failed_count += 1
        translations.append(result)
        time.sleep(delay)

    print(f"Google Translate done. Fallbacks: {failed_count}/{len(texts)}")
    return translations