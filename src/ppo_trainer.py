from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, DataCollatorForSeq2Seq
from trl import AutoModelForSeq2SeqLMWithValueHead, PPOConfig, PPOTrainer

from .data import DataConfig
from .utils import batch_nested_lookup


@dataclass
class PPOPipelineConfig:
    run_name: str
    seed: int
    policy_model_name: str
    reward_model_name: str
    ref_model_name: str
    output_dir: str
    logging_dir: str
    ppo: Dict[str, Any]
    generation: Dict[str, Any]
    dataset: Dict[str, Any]


def build_reward_fn(reward_model_name: str):
    from transformers import AutoModelForSequenceClassification

    reward_model = AutoModelForSequenceClassification.from_pretrained(reward_model_name)
    tokenizer = AutoTokenizer.from_pretrained(reward_model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    reward_model.cuda()
    reward_model.eval()

    def score(samples, queries):
        inputs = tokenizer(
            [q + tokenizer.eos_token + s for q, s in zip(queries, samples)],
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(reward_model.device)
        with torch.no_grad():
            scores = reward_model(**inputs).logits.squeeze(-1)
        return scores

    return score


def train(cfg: PPOPipelineConfig):
    torch.manual_seed(cfg.seed)

    policy = AutoModelForSeq2SeqLMWithValueHead.from_pretrained(cfg.policy_model_name)
    ref_model = AutoModelForSeq2SeqLMWithValueHead.from_pretrained(cfg.ref_model_name)
    tokenizer = AutoTokenizer.from_pretrained(cfg.policy_model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_dataset = load_dataset(
        cfg.dataset["name"],
        cfg.dataset["config"],
        trust_remote_code=True,
    )[cfg.dataset["split"]]

    def tokenize_fn(batch):
        texts = batch_nested_lookup(batch, cfg.dataset["text_column"])
        tokens = tokenizer(
            texts,
            truncation=True,
            max_length=2048,
            padding="max_length",
        )
        return tokens

    tokenized = raw_dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=raw_dataset.column_names,
    )
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask"])

    reward_fn = build_reward_fn(cfg.reward_model_name)

    ppo_config = PPOConfig(
        accelerator_kwargs={"log_with": "tensorboard"},
        project_kwargs={"logging_dir": cfg.logging_dir},
        run_name=cfg.run_name,
        seed=cfg.seed,
        **cfg.ppo,
    )

    trainer = PPOTrainer(
        config=ppo_config,
        model=policy,
        ref_model=ref_model,
        tokenizer=tokenizer,
        dataset=tokenized,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=policy.base_model),
    )

    generation_kwargs = cfg.generation

    for step, batch in enumerate(trainer.dataloader):
        query_tensors = batch["input_ids"]
        response_tensors = trainer.generate(
            query_tensors,
            return_prompt=False,
            **generation_kwargs,
        )
        responses = tokenizer.batch_decode(response_tensors, skip_special_tokens=True)
        queries = tokenizer.batch_decode(query_tensors, skip_special_tokens=True)

        rewards = reward_fn(responses, queries)
        trainer.step(query_tensors, response_tensors, rewards)

    output_path = Path(cfg.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)

    cfg_path = output_path / "ppo_config.json"
    cfg_path.write_text(json.dumps(asdict(cfg), indent=2))
