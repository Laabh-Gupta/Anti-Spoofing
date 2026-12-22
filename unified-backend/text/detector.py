import math

import torch
from fastapi import HTTPException
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from core import DEVICE, MAX_CHARACTERS, MAX_SEGMENTS, checkpoint, summarize
from links import article_text
from prepare_models import MODELS
from .extract_text import extract_text


@checkpoint
def get_model():
    tokenizer = AutoTokenizer.from_pretrained(MODELS, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODELS, local_files_only=True, use_safetensors=True,
    )
    if model.config.id2label != {0: "HUMAN", 1: "AI"}:
        raise ValueError("Unexpected text model labels")
    return model.to(DEVICE).eval(), tokenizer


def analyze_text(text):
    text = text.strip()
    if len(text) > MAX_CHARACTERS:
        raise HTTPException(413, "Use up to 40,000 characters of text.")
    words = len(text.split())
    if words < 20 or "\x00" in text or sum(c.isalpha() for c in text) < 40:
        raise HTTPException(422, "Provide at least 20 words of readable English text.")
    model, tokenizer = get_model()
    ids = tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False)
    # DistilBERT encloses each passage in [CLS] and [SEP].
    capacity = 256 - 2
    count = math.ceil(len(ids) / capacity)
    if not count or count > MAX_SEGMENTS:
        raise HTTPException(413, "Use a shorter passage of up to about 8,000 tokens.")
    size = math.ceil(len(ids) / count)
    chunks = [torch.tensor([tokenizer.cls_token_id, *ids[i:i+size], tokenizer.sep_token_id])
              for i in range(0, len(ids), size)]
    scores = []
    for start in range(0, len(chunks), 4):
        batch = chunks[start:start+4]
        padded = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True,
                                                padding_value=tokenizer.pad_token_id).to(DEVICE)
        lengths = torch.tensor(list(map(len, batch)), device=DEVICE)
        mask = torch.arange(padded.shape[1], device=DEVICE) < lengths[:, None]
        logits = model(input_ids=padded, attention_mask=mask).logits
        scores.extend(logits.softmax(1)[:, 1].tolist())
    reason = None
    if ids.count(tokenizer.unk_token_id) > 0.1 * len(ids):
        reason = "This English model could not recognize much of the text."
    elif words < 50:
        reason = "Short passages give unreliable results. Try at least 50 words."
    return summarize("text", scores, "DistilBERT · HC3", f"{words:,} words", reason=reason)


def predict(filename, data):
    try:
        text = article_text(data) if filename.endswith(".html") else extract_text(filename, data)
    except Exception as exc:
        raise HTTPException(422, "Use readable UTF-8 text, DOCX or an unlocked PDF up to 50 pages.") from exc
    return analyze_text(text)
