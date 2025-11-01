from __future__ import annotations

from typing import Any, Iterable, List


def nested_lookup(example: dict, path: str) -> Any:
    keys: Iterable[str] = path.split("/")
    value: Any = example
    for key in keys:
        value = value[key]
    return value


def batch_nested_lookup(batch: dict, path: str) -> List[Any]:
    keys = path.split("/")
    data: Any = batch
    for key in keys:
        if isinstance(data, list):
            data = [item[key] for item in data]
        else:
            data = data[key]
    return data
