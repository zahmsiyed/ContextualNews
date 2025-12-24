Finetune README
================

This folder contains helpers to prepare a supervised fine-tuning (SFT)
dataset from generated newsletters and a training script that uses PEFT/LoRA
to adapt a base causal LM.

Quick start
-----------

1. Prepare dataset from generated newsletter(s):

```bash
python finetune/prepare_dataset.py --inputs output/newsletter.md --out dataset/newsletter.jsonl
```

2. Install dependencies (see project `requirements.txt` — additional packages are required):

```bash
python -m pip install -r requirements.txt
```

3. Run training (example):

```bash
python finetune/train.py \
  --data dataset/newsletter.jsonl \
  --output_dir models/newsletter-lora \
  --model_name_or_path facebook/opt-1.3b \
  --per_device_train_batch_size 4 \
  --num_train_epochs 3
```

Notes & recommendations
-----------------------
- Use a small/medium base model for local experimentation (e.g., OPT 1.3B, or other community small models).
- For better performance and smaller fine-tuning memory footprint, use bitsandbytes and GPU(s).
- The provided train script is a template. For production training, add eval set, checkpointing strategies, and hyperparameter tuning.

If you want, I can:
- Add an evaluation script to compute ROUGE/BLEU or other metrics against held-out newsletters.
- Add an LLM-based data augmentation step to expand the training set.
