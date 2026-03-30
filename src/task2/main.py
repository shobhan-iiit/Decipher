import os
import sys
import torch
import yaml
from torch.utils.data import DataLoader

from src.task2.task2_data import build_datasets
from src.task2.task2_models import SSMModel, BiLSTMModel
from src.task2.task2_trainer import Task2Trainer

# Optional imports
try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

def run_task2(model_name: str, config: dict, mode: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Task 2] Device: {device}")
    print(f"[Task 2] Model: {model_name} | Mode: {mode}")

    mc = config.get("model", {})
    dc = config.get("data", {})
    tc = config.get("training", {})
    pc = config.get("paths", {})

    data_file = pc.get("data_file", "data/plain.txt")

    # Build datasets
    vocab, train_ds, val_ds, test_ds = build_datasets(
        data_file=data_file,
        model_name=model_name,
        seq_len=dc.get("seq_len", 128),
        max_vocab=dc.get("max_vocab", 30000),
        mask_prob=dc.get("mask_prob", 0.15),
    )

    nw = tc.get("num_workers", 2)
    bs = tc.get("batch_size", 64)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True,
                              num_workers=nw, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False,
                            num_workers=nw, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False,
                             num_workers=nw, pin_memory=True)

    # Build model
    vocab_size = len(vocab)
    if model_name == "ssm":
        model = SSMModel(
            vocab_size=vocab_size,
            embedding_dim=mc.get("embedding_dim", 256),
            hidden_dim=mc.get("hidden_dim", 512),
            state_dim=mc.get("state_dim", 64),
            n_layers=mc.get("n_layers", 4),
            dropout=mc.get("dropout", 0.1),
            pad_id=vocab.pad_id,
        )
    else:  # bilstm
        model = BiLSTMModel(
            vocab_size=vocab_size,
            embed_dim=mc.get("embedding_dim", 256),
            hidden_dim=mc.get("hidden_dim", 512),
            n_layers=mc.get("n_layers", 2),
            dropout=mc.get("dropout", 0.15),
            pad_id=vocab.pad_id,
        )

    trainer = Task2Trainer(
        model=model,
        model_name=model_name,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        vocab=vocab,
        config=config,
        device=device,
    )

    # WandB
    wandb_run = None
    lc = config.get("logging", {})
    if HAS_WANDB and mode in ("train", "both"):
        try:
            wandb_run = wandb.init(
                project=lc.get("wandb_project", "inlp-a3-task2"),
                name=lc.get("wandb_run_name", f"{model_name}"),
                config=config,
                reinit=True,
            )
        except Exception as e:
            print(f"[WandB] Init failed: {e}")

    # HF repo
    hf_config = config.get("huggingface", {})
    hf_repo = hf_config.get("repo_id") if hf_config.get("enabled", False) else None

    if mode == "train":
        trainer.train(wandb_run=wandb_run, hf_repo=hf_repo)
    elif mode == "evaluate":
        trainer._load_checkpoint()
        trainer.evaluate()
    elif mode == "both":
        trainer.train(wandb_run=wandb_run, hf_repo=hf_repo)

    if wandb_run:
        wandb_run.finish()

def main(config_path: str, mode: str = "evaluate"):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    model_name = "ssm" if "ssm" in config_path else "bilstm"
    run_task2(model_name, config, mode)
