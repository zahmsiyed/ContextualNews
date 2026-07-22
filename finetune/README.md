# Experimental LoRA fine-tuning workflow

This folder contains an experimental supervised fine-tuning (SFT) workflow for
adapting a small causal language model to the newsletter format used by this
project. It can prepare examples, request LLM-generated paraphrases, train a
LoRA adapter, inspect training logs, and generate sample text.

The included dataset and adapter are a small proof of concept, not a production
model or a meaningful quality benchmark. The raw dataset contains five source
article examples, and random row-level splitting of augmented paraphrases can
place closely related examples in both the training and evaluation sets.

## Setup

Run every command below from the repository root. Create and activate a Python
environment, then install the project dependencies:

```bash
python3 -m pip install -r requirements-finetune.txt
```

Training and generation download the selected base model from Hugging Face when
it is not already cached. Full training is substantially faster on a CUDA GPU.
The current scripts select CUDA when available and otherwise use CPU; they do
not select Apple MPS. `bitsandbytes` is platform-specific, and the existing
`--use_bnb` option is retained for compatibility but does not currently change
model loading.

## Workflow

### 1. Prepare a dataset

Convert one or more generated newsletters into JSONL records with `input` and
`output` fields:

```bash
python3 -m finetune.prepare_dataset \
  --inputs output/newsletter.md \
  --out finetune/dataset/newsletter.jsonl
```

The parser targets the Markdown structure emitted by the newsletter generator.
Current newsletter files do not include the optional `Body (from RSS):` block,
so prepared prompts generally contain a title and an empty body.

### 2. Optionally augment examples

`augment_dataset.py` asks the provider in `config.yaml` for paraphrases. For the
OpenAI provider, `OPENAI_API_KEY` must already be present in the environment.
This command makes paid API calls and does not cache responses between runs.

```bash
python3 -m finetune.augment_dataset \
  --in finetune/dataset/newsletter.jsonl \
  --out finetune/dataset/newsletter.aug.jsonl \
  --n 3
```

Original examples are always retained. If an LLM call fails, the script keeps
the row count stable by using the original output for that attempted
paraphrase.

### 3. Check preprocessing

The training script's dry run prints token and label tensor shapes without
calling `Trainer.train()`:

```bash
python3 -m finetune.train \
  --data finetune/dataset/newsletter.aug.jsonl \
  --model_name_or_path facebook/opt-125m \
  --dry_run
```

This mode still downloads and loads the base model and attaches LoRA before it
exits. For a real one-example optimizer smoke test that also saves an adapter,
use:

```bash
python3 -m finetune.dry_run_step \
  --data finetune/dataset/newsletter.jsonl \
  --model facebook/opt-125m \
  --output_dir finetune/models/newsletter-lora-dry-step
```

### 4. Train an adapter

```bash
python3 -m finetune.train \
  --data finetune/dataset/newsletter.aug.jsonl \
  --output_dir finetune/models/newsletter-lora-opt125m \
  --model_name_or_path facebook/opt-125m \
  --per_device_train_batch_size 4 \
  --num_train_epochs 3
```

Training writes LoRA adapter weights, tokenizer files, checkpoints,
`eval_results.json`, and, when plotting succeeds, `training_loss.png`. Prompt
tokens are masked with `-100`, so the loss is calculated only over target
tokens. The split uses a fixed seed but does not group paraphrases by their
source article.

### 5. Inspect a run

```bash
python3 -m finetune.analyze_training \
  --path finetune/models/newsletter-lora-opt125m
```

This prints saved evaluation results, summarizes the latest checkpoint, and
offers simple heuristic suggestions. Treat those suggestions as exploratory,
not automated model diagnostics.

### 6. Generate samples

```bash
python3 -m finetune.generate_with_lora \
  --adapter_dir finetune/models/newsletter-lora-opt125m \
  --base_model facebook/opt-125m \
  --output_dir distilled_model_output
```

Pass `--prompt` with actual article material for a useful sample. The default
prompt specifies only the desired section structure. Generated Markdown keeps
the complete decoded prompt plus continuation, matching the original script's
behavior.

## Separate newsletter evaluation

From the repository root, `eval_newsletters.py` evaluates
`output/newsletter.md`. It computes Flesch Reading Ease over the full Markdown
document and BERTScore between each article summary and freshly retrieved
Wikipedia context:

```bash
python3 eval_newsletters.py
```

This evaluation needs internet access for Wikipedia and may download a
BERTScore model on first use. Because the reference context is live and
title-derived, the score is best interpreted as topical alignment rather than
factual correctness.

## Checked-in artifacts

`finetune/models/` contains the original experiment's adapters, tokenizer
files, metrics, plot, and Trainer checkpoints. Some checkpoint files use
PyTorch serialization; only load checkpoint files from a source you trust.
