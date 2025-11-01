from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional

from datasets import DatasetDict, load_dataset

from .utils import nested_lookup


@dataclass
class DataConfig:
    name: str
    config: str
    split: str
    text_column: str
    summary_column: Optional[str] = None
    chosen_column: Optional[str] = None
    rejected_column: Optional[str] = None
    filter_column: Optional[str] = None
    filter_value: Optional[str] = None
    eval_split: Optional[str] = None


def load_sft_dataset(cfg: DataConfig, preprocess_fn: Callable) -> DatasetDict:
    data = load_dataset(cfg.name, cfg.config, trust_remote_code=True)
    split = data[cfg.split]
    if cfg.filter_column and cfg.filter_value:
        split = split.filter(
            lambda x: nested_lookup(x, cfg.filter_column) == cfg.filter_value  # type: ignore[name-defined]
        )

    tokenized = split.map(
        preprocess_fn,
        batched=True,
        remove_columns=split.column_names,
    )
    result = {"train": tokenized}
    if cfg.eval_split and cfg.eval_split in data:
        eval_split = data[cfg.eval_split].map(
            preprocess_fn,
            batched=True,
            remove_columns=data[cfg.eval_split].column_names,
        )
        result["validation"] = eval_split
    return DatasetDict(result)


def load_comparisons_dataset(cfg: DataConfig, preprocess_fn: Callable) -> DatasetDict:
    data = load_dataset(cfg.name, cfg.config, trust_remote_code=True)
    train_processed = data[cfg.split].map(
        preprocess_fn,
        batched=True,
        remove_columns=data[cfg.split].column_names,
    )
    result = {"train": train_processed}
    eval_split = cfg.eval_split or "validation"
    if eval_split in data:
        eval_processed = data[eval_split].map(
            preprocess_fn,
            batched=True,
            remove_columns=data[eval_split].column_names,
        )
        result["validation"] = eval_processed
    return DatasetDict(result)
