# Contextual News

Contextual News turns a personal interest profile into a ranked news brief. It collects RSS stories, scores them for relevance and relative recency, adds background from Wikipedia, and asks an LLM to produce a concise Markdown newsletter.

[View a sample newsletter](output/newsletter.md)

> This is a local-first prototype. It calls external RSS feeds, Wikipedia, Hugging Face, and whichever LLM provider you configure. Review generated claims before relying on or publishing them.

## What it does

- Collects stories from configurable RSS feeds.
- Matches stories to a free-form interest profile with sentence embeddings.
- Ranks results using interest, recency, and source-quality signals.
- Retrieves related Wikipedia summaries for historical context.
- Generates a structured Markdown newsletter with OpenAI or a local llama.cpp model.
- Supports both a command-line workflow and a React/FastAPI web interface.
- Includes an experimental LoRA fine-tuning workflow for newsletter generation.

## How it works

```mermaid
flowchart LR
    A["RSS feeds"] --> B["Fetch articles"]
    P["Interest profile"] --> C["Semantic matching"]
    B --> C
    C --> D["Rank by relevance, recency, and source"]
    D --> E["Retrieve Wikipedia context"]
    E --> F["Generate with configured LLM"]
    F --> G["Markdown newsletter"]
    G --> H["React UI or output file"]
```

## Project structure

| Path | Purpose |
| --- | --- |
| `main.py` | Runs the newsletter pipeline from the command line. |
| `api.py` | Exposes health and newsletter-generation endpoints with FastAPI. |
| `pipeline.py` | Contains fetching, matching, ranking, context retrieval, and generation stages. |
| `llm_client.py` | Provides a small OpenAI/llama.cpp abstraction. |
| `config_helpers.py` | Loads YAML and builds provider-neutral LLM settings. |
| `config.yaml` | Configures providers, feeds, interests, and retrieval limits. |
| `localserver/` | React and Vite frontend. |
| `finetune/` | Experimental dataset, LoRA training, generation, and analysis tools. |
| `output/` | Example and locally generated newsletters. |

## Prerequisites

- Python 3.10 or newer, using a release supported by the PyTorch and Transformers wheels for your platform
- Node.js `^20.19.0` or `>=22.12.0` for the frontend
- An OpenAI API key when either configured provider is `openai`
- Optionally, a GGUF model and llama.cpp for local generation

The first semantic-matching run downloads the `all-MiniLM-L6-v2` sentence-transformer model.

## Quick start

### 1. Install the backend

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

Replace the placeholder in `.env` with your key:

```dotenv
OPENAI_API_KEY=your-api-key-here
```

The committed `config.yaml` uses OpenAI for newsletter writing and a local llama.cpp model for article summarization and Wikipedia-query generation. For an OpenAI-only setup, replace its `llm_wiki` section with:

```yaml
llm_wiki:
  provider: "openai"
  openai_model: "gpt-4o-mini"
  temperature: 0.2
  max_tokens: 200
```

To keep the default local-provider setup instead, see [Local llama.cpp setup](#local-llamacpp-setup).

### 2. Start the API

```bash
uvicorn api:app --reload --port 8000
```

Check that it is available at [http://localhost:8000/health](http://localhost:8000/health).

### 3. Start the frontend

In a second terminal:

```bash
cd localserver
npm ci
npm run dev
```

Open [http://localhost:5173](http://localhost:5173). The frontend saves the selected interest profile in browser `localStorage` and sends generation requests to the local API.

To use a backend at another address, set `VITE_API_BASE_URL` before starting Vite:

```bash
VITE_API_BASE_URL=http://localhost:9000 npm run dev
```

## Command-line usage

The CLI uses `interest.description` and the retrieval settings from `config.yaml`:

```bash
python main.py
```

It writes a dated Markdown file to the configured `llm.output_dir`, which defaults to `output/`.

## API

`POST /generate` accepts an interest profile plus article and Wikipedia limits:

```bash
curl -X POST http://localhost:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{
    "interest_profile": "AI policy, chip supply chains, and model safety",
    "num_top_articles": 5,
    "num_wiki_passages": 3
  }'
```

The response contains one field:

```json
{
  "markdown": "# Daily Contextual Newsletter\n..."
}
```

Each successfully completed API generation is also saved under the configured output directory.

## Configuration

| Setting | Meaning |
| --- | --- |
| `llm` | Provider, model, temperature, token limit, and output directory for newsletter writing. |
| `llm_wiki` | Provider and model used to summarize articles and build Wikipedia queries. |
| `interest.description` | Interest profile used by the CLI. The web UI supplies its own profile. |
| `rss_sources` | RSS feed URLs queried in order. |
| `retrieval.num_articles` | Maximum total number of fetched articles. |
| `retrieval.num_top_articles` | Number of ranked stories included by the CLI. The API accepts this per request. |
| `retrieval.num_wiki_passages` | Maximum Wikipedia pages per CLI story. The API accepts this per request. |

Supported LLM providers are:

- `openai`: set `openai_model` and `OPENAI_API_KEY`.
- `llama`: set `llama_model_path` to a local GGUF file.

### Local llama.cpp setup

Install the optional provider dependency:

```bash
python -m pip install -r requirements-local.txt
```

Download a compatible GGUF model separately, keep it outside version control, and point `llm_wiki.llama_model_path` or `llm.llama_model_path` to it. You can optionally set `LLAMA_CPP_THREADS` in `.env` or your shell.

## Fine-tuning experiments

The `finetune/` directory contains an experimental LoRA workflow built around the small included newsletter dataset. Install its additional dependencies with:

```bash
python -m pip install -r requirements-finetune.txt
```

See [finetune/README.md](finetune/README.md) for dataset preparation, augmentation, training, evaluation, and generation commands. The included metrics and checkpoints are research artifacts from a very small dataset, not a production benchmark.

## Development checks

```bash
python -m compileall -q main.py api.py pipeline.py llm_client.py config_helpers.py finetune eval_newsletters.py
npm --prefix localserver run lint
npm --prefix localserver run build
```

There is not yet an automated Python or frontend test suite; the frontend currently relies on lint and build checks. The most valuable next addition would be mocked tests for ranking, Wikipedia-query fallback, newsletter assembly, and API error paths.

## Limitations and privacy

- RSS feeds can move, reject automated requests, or omit publication dates.
- The article limit is filled in feed order, so earlier feeds can dominate a run.
- Wikipedia retrieval and LLM generation can fail independently or return imperfect context.
- The API is intended for local development: it has no authentication or per-user cost controls.
- Interest profiles are stored in the browser and currently included in backend logs.
- Generated newsletters may contain errors or unsupported inferences; verify important claims against primary sources.

## License

No license has been selected yet. Add one before inviting others to copy, modify, or redistribute the project.
