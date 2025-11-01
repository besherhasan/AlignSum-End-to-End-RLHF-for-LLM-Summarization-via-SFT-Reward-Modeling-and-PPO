from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments

from .data import DataConfig, load_sft_dataset
from .models import ModelConfig, load_policy_model
from .utils import batch_nested_lookup, nested_lookup


@dataclass
class SFTConfig:
    run_name: str
    seed: int
    model_name: str
    output_dir: str
    logging_dir: str
    train: Dict[str, Any]
    eval: Dict[str, Any]
    dataset: Dict[str, Any]


def build_preprocess_function(tokenizer, cfg: SFTConfig):
    max_source = cfg.train["max_source_length"]
    max_target = cfg.train["max_target_length"]
    text_path = cfg.dataset["text_column"]
    summary_path = cfg.dataset["summary_column"]

    def preprocess(batch):
        inputs = batch_nested_lookup(batch, text_path)
        targets = batch_nested_lookup(batch, summary_path)
        model_inputs = tokenizer(
            inputs,
            max_length=max_source,
            truncation=True,
            padding="max_length",
        )
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(
                targets,
                max_length=max_target,
                truncation=True,
                padding="max_length",
            )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return preprocess


def maybe_wrap_lora(model, cfg: SFTConfig):
    lora_cfg = cfg.train.get("lora", {})
    if not lora_cfg.get("enabled", False):
        return model
    model = prepare_model_for_kbit_training(model)
    peft_config = LoraConfig(
        r=lora_cfg.get("r", 8),
        lora_alpha=lora_cfg.get("alpha", 16),
        target_modules=lora_cfg.get("target_modules", None),
        lora_dropout=lora_cfg.get("dropout", 0.05),
        bias="none",
        task_type="SEQ_2_SEQ_LM",
    )
    return get_peft_model(model, peft_config)


def train(cfg: SFTConfig):
    torch.manual_seed(cfg.seed)

    model, tokenizer = load_policy_model(ModelConfig(cfg.model_name))
    model = maybe_wrap_lora(model, cfg)

    preprocess_fn = build_preprocess_function(tokenizer, cfg)
    dataset = load_sft_dataset(DataConfig(**cfg.dataset), preprocess_fn)

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
    training_args = Seq2SeqTrainingArguments(
        output_dir=cfg.output_dir,
        logging_dir=cfg.logging_dir,
        report_to=["tensorboard"],
        run_name=cfg.run_name,
        save_strategy="epoch",
        evaluation_strategy="steps",
        logging_steps=50,
        eval_steps=cfg.eval.get("validation_steps", 500),
        predict_with_generate=True,
        generation_max_length=cfg.eval.get("generation_max_length", 256),
        generation_num_beams=cfg.eval.get("generation_num_beams", 4),
        **{k: v for k, v in cfg.train.items() if k not in {"lora", "max_source_length", "max_target_length"}},
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset.get("validation"),
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    trainer.train()
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)

    cfg_path = Path(cfg.output_dir) / "sft_config.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(asdict(cfg), indent=2))
