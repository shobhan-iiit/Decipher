"""Entry point for Task 1 — LSTM Cipher Decryption.

Prints detailed logs: loss, character accuracy, sample predictions every epoch.
"""

import os
import yaml
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.task1.dataset import get_dataloaders
from src.task1.models import build_model
from src.task1.engine import train_one_epoch, validate, evaluate_full, save_results
from src.utils.checkpoints import save_checkpoint, load_checkpoint

try:
    from src.utils.hf_wandb import init_wandb, log_wandb, finish_wandb, save_and_push
    HAS_WANDB = True
except Exception:
    HAS_WANDB = False


def _load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def _header(text, char="=", width=70):
    print(f"\n{char * width}")
    print(f"  {text}")
    print(f"{char * width}")


def train(cfg):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    _header("TASK 1  --  LSTM CIPHER DECRYPTION  --  TRAINING")
    print(f"  Device              : {device}")
    if device == "cuda":
        print(f"  GPU                 : {torch.cuda.get_device_name(0)}")
        print(f"  GPU Memory          : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    train_loader, val_loader, test_loader, cipher_vocab, plain_vocab = get_dataloaders(cfg)
    print(f"  Cipher Vocabulary   : {cfg['cipher_vocab_size']} tokens")
    print(f"  Plain Vocabulary    : {cfg['plain_vocab_size']} tokens")
    print(f"  Training Samples    : {len(train_loader.dataset):,}")
    print(f"  Validation Samples  : {len(val_loader.dataset):,}")
    print(f"  Test Samples        : {len(test_loader.dataset):,}")
    print(f"  Batch Size          : {cfg.get('batch_size', 256)}")
    print(f"  Max Sequence Length : {cfg.get('max_seq_len', 256)}")

    model = build_model(cfg, cell_type="lstm", device=device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  Model Type          : LSTM (Custom LSTMCellManual -- from scratch)")
    print(f"  Embedding Dim       : {cfg['model']['embed_dim']}")
    print(f"  Hidden Dim          : {cfg['model']['hidden_dim']}")
    print(f"  Number of Layers    : {cfg['model']['num_layers']}")
    print(f"  Dropout             : {cfg['model']['dropout']}")
    print(f"  Total Parameters    : {total_params:,}")

    lr = cfg["training"]["learning_rate"]
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg["training"]["lr_step_size"], gamma=cfg["training"]["lr_gamma"])
    criterion = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=cfg["training"].get("label_smoothing", 0.0))

    print(f"\n  Optimizer           : Adam  (lr={lr})")
    print(f"  Scheduler           : StepLR  (step={cfg['training']['lr_step_size']}, gamma={cfg['training']['lr_gamma']})")
    print(f"  Gradient Clipping   : {cfg['training']['clip_grad']}")
    print(f"  Early Stopping      : patience={cfg['training']['patience']}")

    use_wandb = cfg.get("wandb", {}).get("enabled", False) and HAS_WANDB
    if use_wandb:
        init_wandb(project=cfg["wandb"]["project"], config=cfg, name="task1_lstm")
        print(f"  WandB               : enabled  (project={cfg['wandb']['project']})")
    else:
        print(f"  WandB               : disabled")

    epochs = cfg["training"]["epochs"]
    clip_grad = cfg["training"]["clip_grad"]
    patience = cfg["training"]["patience"]
    ckpt_dir = cfg.get("checkpoint_dir", "checkpoints/task1")
    os.makedirs(ckpt_dir, exist_ok=True)

    best_val_loss = float("inf")
    patience_counter = 0
    train_losses, val_losses, val_accuracies = [], [], []

    _header("STARTING TRAINING", char="-")

    for epoch in range(1, epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"\n{'.' * 70}")
        print(f"  Epoch {epoch}/{epochs}    lr = {current_lr:.6f}")
        print(f"{'.' * 70}")

        train_loss, train_accuracy = train_one_epoch(
            model, train_loader, optimizer, criterion, device, clip_grad,
            plain_vocab=plain_vocab, epoch=epoch,
        )
        val_loss, val_accuracy = validate(
            model, val_loader, criterion, device,
            plain_vocab=plain_vocab, print_samples=(epoch % 5 == 1 or epoch == epochs),
        )
        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accuracies.append(val_accuracy)

        print(f"\n  Epoch {epoch} Summary")
        print(f"  {'─' * 46}")
        print(f"  {'Train Loss':<28}: {train_loss:.6f}")
        print(f"  {'Train Char Accuracy':<28}: {train_accuracy*100:.2f}%")
        print(f"  {'Val Loss':<28}: {val_loss:.6f}")
        print(f"  {'Val Char Accuracy':<28}: {val_accuracy*100:.2f}%")
        print(f"  {'Learning Rate':<28}: {current_lr:.6f}")
        print(f"  {'─' * 46}")

        if use_wandb:
            log_wandb({"training_loss": train_loss, "training_character_accuracy": train_accuracy,
                        "validation_loss": val_loss, "validation_character_accuracy": val_accuracy,
                        "learning_rate": current_lr}, step=epoch)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            save_checkpoint(model, optimizer, epoch, val_loss, os.path.join(ckpt_dir, "lstm_best.pt"))
            print(f"  ** New best model saved  (val_loss={val_loss:.6f}, val_acc={val_accuracy*100:.2f}%)")
        else:
            patience_counter += 1
            print(f"  No improvement.  Patience counter: {patience_counter}/{patience}")
            if patience_counter >= patience:
                print(f"\n  Early stopping triggered at epoch {epoch}.")
                break

    os.makedirs("outputs/plots", exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(train_losses, label="Training Loss", linewidth=2)
    ax1.plot(val_losses, label="Validation Loss", linewidth=2)
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.set_title("Task 1 -- LSTM: Loss"); ax1.legend(); ax1.grid(alpha=0.3)
    ax2.plot([a * 100 for a in val_accuracies], label="Validation Char Accuracy", linewidth=2, color="green")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy (%)"); ax2.set_title("Task 1 -- LSTM: Accuracy"); ax2.legend(); ax2.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig("outputs/plots/task1_lstm_loss.png", dpi=150); plt.close()
    print(f"\n  >> Plot saved to: outputs/plots/task1_lstm_loss.png")

    hf_cfg = cfg.get("huggingface", {})
    if hf_cfg.get("enabled", False):
        try:
            save_and_push(model, hf_cfg["repo_id"], filename="task1_lstm_best.pt", local_dir=ckpt_dir)
            print(f"  >> Pushed to HuggingFace: {hf_cfg['repo_id']}")
        except Exception as e:
            print(f"  HuggingFace push failed: {e}")

    if use_wandb:
        finish_wandb()
    _header("LSTM TRAINING COMPLETE")


def evaluate(cfg):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _header("TASK 1  --  LSTM CIPHER DECRYPTION  --  EVALUATION")
    print(f"  Device: {device}")

    train_loader, val_loader, test_loader, cipher_vocab, plain_vocab = get_dataloaders(cfg)
    model = build_model(cfg, cell_type="lstm", device=device)

    ckpt_dir = cfg.get("checkpoint_dir", "checkpoints/task1")
    ckpt_path = os.path.join(ckpt_dir, "lstm_best.pt")
    if not os.path.isfile(ckpt_path):
        hf_cfg = cfg.get("huggingface", {})
        if hf_cfg.get("enabled", False):
            from src.utils.hf_wandb import load_from_hub
            model = load_from_hub(model, hf_cfg["repo_id"], filename="task1_lstm_best.pt", local_dir=ckpt_dir, device=device)
            print(f"  >> Checkpoint loaded from HuggingFace.")
        else:
            print(f"  ERROR: No checkpoint found at {ckpt_path}"); return
    else:
        info = load_checkpoint(ckpt_path, model, device=device)
        print(f"  >> Checkpoint loaded: {ckpt_path}  (epoch={info['epoch']}, loss={info['loss']:.4f})")

    _header("TEST SET RESULTS", char="-")
    test_metrics, test_samples = evaluate_full(model, test_loader, plain_vocab, device)
    print(f"\n  {'Character Accuracy':<32}: {test_metrics['character_accuracy']*100:.2f}%")
    print(f"  {'Word Accuracy':<32}: {test_metrics['word_accuracy']*100:.2f}%")
    print(f"  {'Avg Levenshtein Distance':<32}: {test_metrics['average_levenshtein_distance']:.2f}")
    print(f"  {'Total Characters Evaluated':<32}: {test_metrics['total_characters_evaluated']:,}")
    print(f"  {'Total Sequences Evaluated':<32}: {test_metrics['total_sequences_evaluated']:,}")

    print(f"\n  Sample Test Predictions")
    print(f"  {'─' * 50}")
    for i, (pred, target) in enumerate(test_samples[:5]):
        matches = sum(p == t for p, t in zip(pred, target))
        acc = matches / max(len(target), 1)
        print(f"  Sample {i+1}  (accuracy: {acc*100:.1f}%)")
        print(f"    target    >> {target[:120]}{'...' if len(target) > 120 else ''}")
        print(f"    predicted >> {pred[:120]}{'...' if len(pred) > 120 else ''}")
        print()

    save_results(test_metrics, test_samples, "outputs/results/task1_lstm.txt")

    _header("VALIDATION SET RESULTS", char="-")
    val_metrics, _ = evaluate_full(model, val_loader, plain_vocab, device)
    print(f"\n  {'Character Accuracy':<32}: {val_metrics['character_accuracy']*100:.2f}%")
    print(f"  {'Word Accuracy':<32}: {val_metrics['word_accuracy']*100:.2f}%")
    print(f"  {'Avg Levenshtein Distance':<32}: {val_metrics['average_levenshtein_distance']:.2f}")
    _header("LSTM EVALUATION COMPLETE")


def main(config_path: str, mode: str = "both"):
    cfg = _load_config(config_path)
    print(f"\n  Config  : {config_path}")
    print(f"  Mode    : {mode}")
    if mode in ("train", "both"):
        train(cfg)
    if mode in ("evaluate", "both"):
        evaluate(cfg)