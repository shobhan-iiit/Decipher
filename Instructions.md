# Introduction to NLP: Assignment 3

We have provided you with the environment for the assignment to ensure uniformity. Ensure you have `uv` installed. Then run `uv sync` to create the environment.

Your code should be run from the `main.py` file using the task subcommands:

```bash
uv run main.py <task> [--config CONFIG_PATH] [--mode {train,evaluate,both}]
```

Available tasks:

| Subcommand     | Description                              | Default Config              |
|----------------|------------------------------------------|-----------------------------|
| `task1_rnn`    | Train/evaluate RNN for decryption        | `config/task1/rnn.yaml`     |
| `task1_lstm`   | Train/evaluate LSTM for decryption       | `config/task1/lstm.yaml`    |
| `task2_bilstm` | Train/evaluate Bi-LSTM for MLM           | `config/task2/bilstm.yaml`  |
| `task2_ssm`    | Train/evaluate SSM for NWP              | `config/task2/ssm.yaml`     |
| `task3_bilstm` | Error correction pipeline using bilstm   | `config/task3/bilstm.yaml`  |
| `task3_ssm`    | Error correction pipeline using ssm      | `config/task3/ssm.yaml`     |

Available modes:

| Mode       | Description                               |
|------------|-------------------------------------------|
| `train`    | Train the model                           |
| `evaluate` | Run inference on trained model (default)  |
| `both`     | Train and then evaluate                   |

Examples:

```bash
uv run main.py task1_rnn
uv run main.py task1_rnn --mode train
uv run main.py task1_rnn --mode evaluate
uv run main.py task1_lstm --mode both
uv run main.py task2_ssm --mode evaluate
uv run main.py task3_bilstm
```

Ensure that the code can be run by the above commands to ensure no penalty during our testing. Adhere to the given directory structure.

In each directory, we have kept a `.gitkeep` file as well, that contains the instruction on which files/code is to be housed in it.

---

## Running Locally

### 1. Prerequisites

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install dependencies
uv sync
```

### 2. Connect HuggingFace

```bash
# Option A: Environment variable
export HF_TOKEN="hf_your_token_here"

# Option B: CLI login (interactive)
uv run huggingface-cli login
```

Get your token from: https://huggingface.co/settings/tokens (create a Write token).

### 3. Connect Weights & Biases (WandB)

```bash
# Option A: Environment variable
export WANDB_API_KEY="your_wandb_api_key"

# Option B: CLI login (interactive)
uv run wandb login
```

Get your API key from: https://wandb.ai/authorize

### 4. Train Task 2 Models Locally

```bash
# Train SSM for Next Word Prediction
uv run main.py task2_ssm --mode train

# Train BiLSTM for Masked Language Modeling
uv run main.py task2_bilstm --mode train

# Or use the standalone script with custom args:
uv run python train_task2.py --model ssm --epochs 20 --batch_size 64 --lr 1e-3 \
    --data_dir . --output_dir outputs --hf_repo your_username/inlp-a3

uv run python train_task2.py --model bilstm --epochs 20 --batch_size 64 --lr 1e-3 \
    --data_dir . --output_dir outputs --hf_repo your_username/inlp-a3
```

### 5. Evaluate Saved Models

```bash
uv run main.py task2_ssm --mode evaluate
uv run main.py task2_bilstm --mode evaluate
```

---

## Running on Kaggle

### Cell 1: Setup Secrets & Login

```python
from kaggle_secrets import UserSecretsClient
import os
secrets = UserSecretsClient()
os.environ["HF_TOKEN"] = secrets.get_secret("HF_TOKEN")
os.environ["WANDB_API_KEY"] = secrets.get_secret("WANDB_API_KEY")

!pip install huggingface_hub wandb -q

from huggingface_hub import login
login(token=os.environ["HF_TOKEN"])
```

### Cell 2: Train SSM

```python
!python train_task2.py --model ssm --epochs 20 \
    --data_dir /kaggle/input/datasets/shobhanparida/inlp-a3-cipher \
    --output_dir /kaggle/working/outputs \
    --hf_repo shobh45/inlp-a3 \
    --batch_size 64 --lr 1e-3
```

### Cell 3: Train BiLSTM

```python
!python train_task2.py --model bilstm --epochs 20 \
    --data_dir /kaggle/input/datasets/shobhanparida/inlp-a3-cipher \
    --output_dir /kaggle/working/outputs \
    --hf_repo shobh45/inlp-a3 \
    --batch_size 64 --lr 1e-3
```

### Kaggle Setup Notes

1. **Add Secrets**: Go to Kaggle notebook → Add-ons → Secrets → add `HF_TOKEN` and `WANDB_API_KEY`
2. **Add Dataset**: Ensure your dataset (containing `plain.txt`) is attached at the path used in `--data_dir`
3. **Upload Code**: Upload `train_task2.py` and the `src/` folder to `/kaggle/working/`
4. **GPU**: Enable GPU under Settings → Accelerator for faster training