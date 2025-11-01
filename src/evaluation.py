from __future__ import annotations

from typing import Dict, List

import numpy as np
from datasets import load_dataset
from evaluate import load as load_metric
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def rouge_score(model_name: str, split: str = "validation", max_samples: int = 256):
    dataset = load_dataset("openai/summarize_from_feedback", "train")[split]
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    rouge = load_metric("rouge")
    samples = dataset.select(range(min(len(dataset), max_samples)))
    preds: List[str] = []
    refs: List[str] = []
    for example in samples:
        inputs = tokenizer(
            example["info"]["article"],
            truncation=True,
            max_length=2048,
            return_tensors="pt",
        )
        output = model.generate(**inputs, max_new_tokens=256)
        preds.append(tokenizer.decode(output[0], skip_special_tokens=True))
        refs.append(example["info"]["summary"])
    results = rouge.compute(predictions=preds, references=refs)
    return results
