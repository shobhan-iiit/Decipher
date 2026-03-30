# INLP Assignment 3: Cipher Decryption and Language Modeling

This repository contains the implementation of **Assignment 3** for the Introduction to Natural Language Processing course (Spring 2026). The project focuses on building neural sequence models from scratch (RNN, LSTM, SSM, Bi-LSTM) to decrypt ciphers and model linguistic patterns of the "Judhanva’s Dominion."

## 🚀 Project Overview

The project is divided into three main tasks:

1.  **Task 1: Cipher Decryption**
    *   Implement and train **RNN** and **LSTM** models from scratch to learn mappings from ciphertext (`cipher_00.txt`) to plaintext (`plain.txt`).
2.  **Task 2: Language Modeling**
    *   **SSM (State Space Model)** for Next Word Prediction (NWP) on the `plain.txt` corpus.
    *   **Bi-LSTM** for Masked Language Modeling (MLM) on the same corpus.
3.  **Task 3: Error Correction Pipeline**
    *   Combines the decryption model (Task 1) with the language models (Task 2) to correct decryption errors caused by simulated solar storms (noisy cipher files `cipher_01.txt` to `cipher_04.txt`).

---

## 📂 Directory Structure

Following the assignment guidelines:

```text
A33/
├── config/             # YAML configurations for all tasks
├── src/                # Modular source code
│   ├── task1/          # RNN/LSTM logic
│   ├── task2/          # SSM/Bi-LSTM language models
│   ├── task3/          # Error correction pipeline & correctors
│   └── utils/          # Shared utilities (checkpoints, HF, WandB)
├── outputs/            # Generated artifacts
│   ├── results/        # Quantitative evaluation results
│   └── plots/          # Training/comparison plots
├── data/               # Assignment datasets and PDF
├── main.py             # Unified entry point for all tasks
├── .env                # Local environment variables (API tokens)
└── pyproject.toml      # Dependency management via uv
```

---

## 🛠️ Setup & Installation

### 1. Prerequisites
Ensure you have [uv](https://astral.sh/uv/) installed.

```bash
# Sync environment and install dependencies
uv sync
```

### 2. Environment Variables
Create a `.env` file in the root directory (already configured in `main.py` via `python-dotenv`) to store your API tokens for model tracking:

```env
HF_TOKEN=your_huggingface_write_token
WANDB_API_KEY=your_wandb_api_key
```

---

## 💻 Usage Instructions

All tasks are executed via `uv run main.py <task> --mode <mode>`.

### Task 1: Decryption
```bash
uv run main.py task1_rnn --mode both
uv run main.py task1_lstm --mode both
```

### Task 2: Language Modeling
```bash
uv run main.py task2_ssm --mode both
uv run main.py task2_bilstm --mode both
```

### Task 3: Error Correction Pipeline
```bash
uv run main.py task3_ssm --mode evaluate
uv run main.py task3_bilstm --mode evaluate
```

**Common Flags:**
- `--config`: Override default YAML config path.
- `--mode`: Options are `train`, `evaluate`, or `both`.

---

## 📝 Assumptions & Notes

1.  **Multiprocessing**: Due to system-specific `too many fds` errors in the `forkserver` of Python 3.14, `num_workers` has been set to **0** in all `config/` files for stability.
2.  **Model Loading**: The pipeline supports loading models from both **local checkpoints** (`checkpoints/`) and **HuggingFace Hub** (`Shobh45/inlp_task2`). By default, it checks local storage first.
3.  **Hardware**: The code automatically detects and uses CUDA if available. If the NVIDIA drivers are outdated, it gracefully falls back to **CPU**.
4.  **Security**: The `.env` file is used to manage credentials locally; ensure it is handled securely according to assignment privacy requirements.

---

## 📊 Metrics
- **Decryption**: Character Accuracy, Word Accuracy, Levenshtein Distance.
- **Language Models**: Perplexity.
- **Error Correction**: BLEU, ROUGE scores, and relative accuracy improvements.

---
**Author:** [Your Name / Roll Number]  
**Deadline:** 27th March 2026 (Extended to 30th March)
