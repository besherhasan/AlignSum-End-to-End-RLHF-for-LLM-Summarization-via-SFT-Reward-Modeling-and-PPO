import argparse
import json
from pathlib import Path

import yaml

from src.sft_trainer import SFTConfig, train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/sft.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        payload = yaml.safe_load(f)
    cfg = SFTConfig(**payload)
    train(cfg)


if __name__ == "__main__":
    main()
