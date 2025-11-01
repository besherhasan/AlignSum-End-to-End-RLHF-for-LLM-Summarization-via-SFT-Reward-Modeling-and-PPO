from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AdamW, AutoTokenizer, get_linear_schedule_with_warmup

from .data import DataConfig, load_comparisons_dataset
from .models import ModelConfig, load_reward_model
from .utils import batch_nested_lookup


@dataclass
class RewardConfig:
    run_name: str
    seed: int
    model_name: str
    output_dir: str
    logging_dir: str
    train: Dict[str, Any]
    dataset: Dict[str, Any]


def build_preprocess_function(tokenizer, cfg: RewardConfig):
    max_source = cfg.train["max_source_length"]
    max_target = cfg.train["max_target_length"]

    def preprocess(batch):
        articles = batch_nested_lookup(batch, cfg.dataset["text_column"])
        chosen = batch_nested_lookup(batch, cfg.dataset["chosen_column"])
        rejected = batch_nested_lookup(batch, cfg.dataset["rejected_column"])

        chosen_inputs = tokenizer(
            [a + tokenizer.eos_token + c for a, c in zip(articles, chosen)],
            max_length=max_source + max_target,
            truncation=True,
            padding="max_length",
        )
        rejected_inputs = tokenizer(
            [a + tokenizer.eos_token + r for a, r in zip(articles, rejected)],
            max_length=max_source + max_target,
            truncation=True,
            padding="max_length",
        )
        return {
            "chosen_input_ids": chosen_inputs["input_ids"],
            "chosen_attention_mask": chosen_inputs["attention_mask"],
            "rejected_input_ids": rejected_inputs["input_ids"],
            "rejected_attention_mask": rejected_inputs["attention_mask"],
        }

    return preprocess


def pairwise_loss(chosen_scores, rejected_scores):
    return -torch.nn.functional.logsigmoid(chosen_scores - rejected_scores).mean()


def train(cfg: RewardConfig):
    torch.manual_seed(cfg.seed)

    model, tokenizer = load_reward_model(ModelConfig(cfg.model_name))
    preprocess_fn = build_preprocess_function(tokenizer, cfg)
    dataset = load_comparisons_dataset(DataConfig(**cfg.dataset), preprocess_fn)
    columns = [
        "chosen_input_ids",
        "chosen_attention_mask",
        "rejected_input_ids",
        "rejected_attention_mask",
    ]
    for split_name, split_dataset in dataset.items():
        split_dataset.set_format(type="torch", columns=columns)

    train_loader = DataLoader(
        dataset["train"],
        batch_size=cfg.train["per_device_train_batch_size"],
        shuffle=True,
    )
    eval_loader = None
    if "validation" in dataset:
        eval_loader = DataLoader(
            dataset["validation"],
            batch_size=cfg.train["per_device_eval_batch_size"],
        )

    optimizer = AdamW(
        model.parameters(),
        lr=cfg.train["learning_rate"],
        weight_decay=cfg.train["weight_decay"],
    )
    total_steps = len(train_loader) * cfg.train["num_train_epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * cfg.train["warmup_ratio"]),
        num_training_steps=total_steps,
    )

    model.train()
    model.cuda()

    for epoch in range(cfg.train["num_train_epochs"]):
        epoch_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Reward epoch {epoch}"):
            optimizer.zero_grad()
            chosen = {
                "input_ids": batch["chosen_input_ids"].cuda(),
                "attention_mask": batch["chosen_attention_mask"].cuda(),
            }
            rejected = {
                "input_ids": batch["rejected_input_ids"].cuda(),
                "attention_mask": batch["rejected_attention_mask"].cuda(),
            }
            chosen_score = model(**chosen).logits.squeeze(-1)
            rejected_score = model(**rejected).logits.squeeze(-1)
            loss = pairwise_loss(chosen_score, rejected_score)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.item()

        print(f"Epoch {epoch} reward loss: {epoch_loss / len(train_loader):.4f}")

    output_path = Path(cfg.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)

    cfg_path = output_path / "reward_config.json"
    cfg_path.write_text(json.dumps(asdict(cfg), indent=2))
