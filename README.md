
This repository implements code and experiments inspired by the paper “C$^2$RAG: Compressed Confidence-Guided Retrieval-Augmented Generation for Enhanced Mathematical Reasoning in Large Language Models”. The goal is to improve the mathematical reasoning performance of large language models (LLMs) by combining retrieval-augmented generation (RAG) with a confidence (or reliability) scoring mechanism to select high-quality retrieval examples that help steer LLM reasoning.

![](imgs/sketch.png)


## Repository structure 🗂️

```
CotConfidence/
├── README.md
├── .env.example          # Example .env (copy and fill to .env)
├── requirements.txt
├── run.py                # Primary entry point: runs experiments and evaluations
├── retrieve_milvus.py    # retrieval script to generate retrieval outputs
├── cot_confidence/       # Implementation modules (config, strategies, DB, evaluation)
├── data/                 # Datasets and processed data
├── results/              # Saved session logs, evaluation outputs
└── draw/                 # Plotting scripts (auxiliary)
```

## Requirements 🛠️

- Python 3.10+ recommended
- See `requirements.txt` for exact Python package dependencies

## Quick start — setup ⚡

1. Clone the repository and change to the project directory:

```bash
git clone https://github.com/tossnewfish/C2RAG
cd C2RAG
```

2. Create and activate a Python virtual environment (Windows example):

```bash
python -m venv .venv
.venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Configure environment variables:

- Copy the provided example and fill in real values:

```bash
# Windows (cmd.exe)
copy .env.example .env
notepad .env
```

- Typical variables to set: API keys and endpoints (OPENAI_API_KEY / OPENAI_API_BASE), embedding model name, reranker/retrieval service keys, and non-secret paths such as VECTOR_DB_PATH and RESULT_PATH.
- Make sure to add `.env` to `.gitignore` so secrets are not committed.

## Generate retrievals🔍

Before running experiments that use retrieval-augmented strategies (RAG) or any strategy that needs chain-of-thought (CoT) exemplars, you must first generate the retrieval results for each math problem. The repository includes a retrieval script that builds or queries the vector store and saves per-question retrieval outputs (examples, contexts, and any precomputed scores).

Run this step once (or any time you update the vector DB / embeddings):

```bash
python retrieve_milvus.py
```

This script will create the retrieval output files (for example, JSON files with retrieved exemplars) in the configured data/results path. By default the project configuration writes retrieval outputs to `data/retrieved_examples.json` (see `RETRIEVE_JSON_PATH` in `utils/config.py`). You can override the output path by setting the environment variable `RETRIEVE_JSON_PATH` in your `.env` file.

### Typical run order 🏃‍♂️

1. Generate retrievals (produces per-question retrieval files used by RAG strategies):

```cmd
python retrieve_milvus.py
```

2. Run experiments and automatic evaluation (uses the retrieval files for strategies that require CoT exemplars):

```cmd
python run.py
```

## Results and outputs 📊

- Evaluations and session logs (JSON) are saved. Each run typically produces:
  - per-question model answers and reasoning chains
  - evaluation scores (accuracy, aggregated metrics)
  - metadata about which retrieved exemplars were used for each question

## Security & privacy notes 🔒

- Do not commit secrets to the repository. Use `.env.example` as a template and keep `.env` private.
- If sensitive data is used for evaluation, remove or anonymize it before sharing results publicly.

## Citing the paper 📜

If you use this code for research or reproduce experiments from the paper, please cite the original work:

C^2RAG: Causal Confidence-Guided Retrieval-Augmented Generation for Enhanced Mathematical Reasoning in Large Language Models
