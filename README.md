# RLHF Summarization Pipeline

End-to-end reinforcement learning from human feedback (RLHF) project for abstractive summarization using the [`openai/summarize_from_feedback`](https://huggingface.co/datasets/openai/summarize_from_feedback) dataset. The pipeline replicates the three-stage alignment recipe:

1. **Supervised fine-tuning (SFT)** of a base summarizer on human-written summaries.
2. **Reward modeling** from pairwise human preferences.
3. **Policy optimisation** with PPO using the learned reward signal.

The repository provides configuration-driven scripts, reusable data utilities, and evaluation helpers. No training is executed during setup; all scripts are ready to launch once resources and credentials are in place.

---

## Project Layout

```
RLHF/
├── configs/                # YAML configs for each training stage
│   ├── ppo.yaml
│   ├── reward.yaml
│   └── sft.yaml
├── data/                   # Optional cache directory for HF datasets
├── notebooks/              # Placeholders for exploration
├── outputs/                # Suggested checkpoint/log directory (generated at runtime)
├── reports/                # Evaluation artifacts
├── scripts/                # CLI entry points
│   ├── run_ppo.py
│   ├── run_reward.py
│   └── run_sft.py
├── src/                    # Core library code
│   ├── data.py
│   ├── evaluation.py
│   ├── models.py
│   ├── ppo_trainer.py
│   ├── reward_trainer.py
│   └── sft_trainer.py
└── requirements.txt
```

---

## Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Optional: log training to Weights & Biases by exporting `WANDB_PROJECT` / `WANDB_ENTITY`.

### Hardware

- SFT and reward modeling target 16–24 GB GPUs (LoRA reduces VRAM).
- PPO typically requires ≥24 GB GPU; adjust batch sizes or use gradient checkpointing across multiple GPUs with `accelerate`.

### Hugging Face Access

The dataset and several base models are hosted on the Hugging Face Hub. Before training, authenticate once per machine:

```bash
huggingface-cli login
```

If you plan to use gated checkpoints (e.g., LLaMA variants), request access on the associated model card first.

---

## Dataset Overview

`openai/summarize_from_feedback` combines Reddit / news articles with human preference data.

- `train` / `validation`: `(article, reference summary)` pairs for SFT.
- `comparisons`: human-ranked pairs (`chosen`, `rejected`) for reward modeling.

Scripts automatically pull the dataset via `datasets.load_dataset`. Use the Hugging Face cache (`HF_HOME`) to avoid repeated downloads. For offline operation, pre-download with `huggingface-cli download`.

> **Compatibility note:** the dataset relies on custom loading code; always pass `trust_remote_code=True` (handled inside `src/data.py`).

### Reference RLHF Results

The original OpenAI paper “Learning to Summarize from Human Feedback” (Stiennon et al., 2020) reports substantial human preference gains when applying RLHF to this dataset. Their Reddit TL;DR evaluation is summarised below and offers a target band for reproducibility (confidence intervals omitted; consult the paper for exact values).

| Model (Stiennon et al., 2020) | Human preference vs TL;DR reference | Human preference vs human-written summaries |
| --- | --- | --- |
| Supervised baseline (BART-Large fine-tuning) | 38 % | 27 % |
| RLHF policy (reward-model PPO) | **65 %** | **52 %** |

Use the `reports/` folder to log analogous metrics from your own runs (e.g., reward-model win rates, ROUGE, human eval). Closing the gap between the SFT baseline and the RLHF policy is a good sanity check.

Example tracking sheet (`reports/results_template.csv`):

| Stage | Checkpoint | Human pref vs reference | Reward model avg | ROUGE-L | Notes |
| --- | --- | --- | --- | --- | --- |
| SFT | outputs/sft | – | 0.12 | 0.247 | LoRA adapters, 3 epochs |
| Reward | outputs/reward | 0.56 | – | – | Bradley–Terry loss 0.31 |
| PPO | outputs/ppo | 0.63 | 0.41 | 0.259 | KL target 0.1, batch 32 |

*(Illustrative values only—replace with real measurements from your experiments.)*

Feel free to duplicate and populate this template as you iterate.

---

## Stage 1 – Supervised Fine-Tuning

Configuration: `configs/sft.yaml`

Key hyperparameters:
- Base model: `google/flan-t5-base` (change to T5/LLaMA style models as desired).
- LoRA adapters enabled by default (`r=16`, `alpha=32`).
- Max source length 2048 tokens, target length 256.

Run (single GPU example):

```bash
python scripts/run_sft.py --config configs/sft.yaml
```

Output:
- Adapter checkpoints at `outputs/sft/`.
- Training logs in `outputs/logs/sft/`.

To swap models, edit `model_name` and LoRA targets in `configs/sft.yaml`.

---

## Stage 2 – Reward Modeling

Configuration: `configs/reward.yaml`

Highlights:
- Uses pairwise Bradley–Terry loss from ranked summaries.
- Concatenates article and summary for classification.
- Stores the reward head checkpoint in `outputs/reward/`.

Launch:

```bash
python scripts/run_reward.py --config configs/reward.yaml
```

Tuning tips:
- Increase `num_train_epochs` (default 1) or adopt random subset sampling for large runs.
- For larger base encoders (e.g., `meta-llama/Meta-Llama-3-8B`), enable 4/8-bit loading in `models.py`.

---

## Stage 3 – PPO RLHF

Configuration: `configs/ppo.yaml`

Pipeline:
1. Loads the LoRA policy (or merged adapter) as actor.
2. Loads frozen reference model.
3. Scores generated summaries via the learned reward model.
4. Performs PPO updates with KL control.

Run:

```bash
python scripts/run_ppo.py --config configs/ppo.yaml
```

Important parameters:
- `policy_model_name`: set to merged SFT weights (merge adapters before PPO if needed).
- `batch_size`, `mini_batch_size`: adjust to GPU memory.
- `init_kl_coef`, `target_kl`: tune to balance exploration.

> **Note:** The provided script offers a template; adapt `trl.PPOTrainer` usage for multi-GPU via `accelerate launch`.

---

## Evaluation

Use `src/evaluation.py` for quick ROUGE scoring:

```python
from src.evaluation import rouge_score
results = rouge_score("outputs/ppo")
print(results)
```

Additional recommendations:
- Compare reward model scores on held-out comparisons.
- Conduct human eval (A/B) on curated article sets.
- Track length, repetition, and toxicity metrics via `evaluate`.

---

## Extending the Project

1. **Model scale-up** – Switch to LLaMA-3 or Mistral; enable Flash-Attention for long contexts.
2. **Context optimization** – Use segmenting/LongT5 for >2k tokens.
3. **Alternative algorithms** – Try DPO, IPO, or RAFT by replacing PPO logic.
4. **Data augmentation** – Combine with CNN/DailyMail or TL;DR datasets for richer SFT pretraining.
5. **Merging adapters** – After SFT PPO, merge LoRA adapters into base weights with `peft` utilities.

---

## Reproducibility Checklist

- Seed management: `seed` key present in every config.
- Config snapshots: dumped alongside checkpoints (`sft_config.json`, `reward_config.json`, `ppo_config.json`).
- Logging: TensorBoard & optional W&B; configure `TORCH_DISTRIBUTED_DEBUG=INFO` for multi-GPU debugging.
- Versioning: track exact dependency versions (`requirements.txt`) and commit Git SHAs of base models.

---

## Safety & Licensing

- Dataset: CC-BY 4.0 (attribute *OpenAI – Summarize from Feedback*).
- Generated summaries may inherit biases from Reddit/news; validate outputs before deployment.
- When sharing models, ensure compliance with base model licenses (Flan-T5 = Apache 2.0; LLaMA variants = custom license).

---

## Quick Commands Reference

```bash
# 1. Supervised fine-tuning
python scripts/run_sft.py --config configs/sft.yaml

# 2. Reward modeling
python scripts/run_reward.py --config configs/reward.yaml

# 3. PPO policy optimization
python scripts/run_ppo.py --config configs/ppo.yaml

# 4. Evaluate ROUGE
python -c "from src.evaluation import rouge_score; print(rouge_score('outputs/ppo'))"
```

This repository now contains everything needed to reproduce an RLHF training pipeline end-to-end once you supply compute and credentials. Happy aligning!
