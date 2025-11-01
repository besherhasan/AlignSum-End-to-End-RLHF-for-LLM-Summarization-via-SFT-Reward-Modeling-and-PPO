import argparse
import yaml

from src.reward_trainer import RewardConfig, train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/reward.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        payload = yaml.safe_load(f)
    cfg = RewardConfig(**payload)
    train(cfg)


if __name__ == "__main__":
    main()
