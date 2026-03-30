"""
Task 2 – Unified trainer for SSM (NWP) and BiLSTM (MLM).
Handles training loop, evaluation, WandB logging, checkpointing, and HF upload.
"""

import os
import math
import time
import json
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# ── Optional imports (graceful fallback) ──
try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

try:
    from huggingface_hub import HfApi
    HAS_HF = True
except ImportError:
    HAS_HF = False


class CosineWarmupScheduler:
    """Linear warmup then cosine decay."""

    def __init__(self, optimizer, warmup_steps: int, total_steps: int, min_lr: float = 1e-6):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        self.base_lrs = [pg["lr"] for pg in optimizer.param_groups]
        self.step_count = 0

    def step(self):
        self.step_count += 1
        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            if self.step_count < self.warmup_steps:
                lr = base_lr * self.step_count / max(1, self.warmup_steps)
            else:
                progress = (self.step_count - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
                lr = self.min_lr + 0.5 * (base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))
            pg["lr"] = lr

    def get_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]


class Task2Trainer:
    """
    Unified trainer for Task 2 models (SSM for NWP, BiLSTM for MLM).
    """

    def __init__(
        self,
        model: nn.Module,
        model_name: str,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        vocab,   # Vocabulary object
        config: dict,
        device: torch.device,
    ):
        self.model = model.to(device)
        self.model_name = model_name
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.vocab = vocab
        self.config = config
        self.device = device

        tc = config.get("training", {})
        self.epochs = int(tc.get("epochs", 20))
        self.grad_clip = float(tc.get("grad_clip", 1.0))
        self.patience = int(tc.get("patience", 5))
        self.label_smoothing = float(tc.get("label_smoothing", 0.1))
        self.log_every = int(config.get("logging", {}).get("log_every", 50))

        # Output paths
        paths = config.get("paths", {})
        self.output_dir = paths.get("output_dir", "outputs")
        self.results_file = paths.get("results_file", f"outputs/results/task2_{model_name}.txt")

        # Loss function
        self.criterion = nn.CrossEntropyLoss(
            ignore_index=-100 if model_name == "bilstm" else vocab.pad_id,
            label_smoothing=self.label_smoothing,
        )

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(tc.get("lr", 1e-3)),
            weight_decay=float(tc.get("weight_decay", 0.01)),
            betas=(0.9, 0.98),
        )

        # Scheduler
        total_steps = len(train_loader) * self.epochs
        warmup = int(tc.get("warmup_steps", 500))
        self.scheduler = CosineWarmupScheduler(self.optimizer, warmup, total_steps)

        # Tracking
        self.best_val_loss = float("inf")
        self.patience_counter = 0
        self.best_model_path = os.path.join(self.output_dir, f"task2_{model_name}_best.pt")

        # Ensure output dirs exist
        os.makedirs(os.path.dirname(self.results_file), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "logs"), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "plots"), exist_ok=True)

        # Count params
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[Trainer] {model_name} | {n_params:,} trainable parameters")

    # ──────────────────────────────────────────
    # Training
    # ──────────────────────────────────────────
    def train(self, wandb_run=None, hf_repo: Optional[str] = None):
        """Full training loop with validation, logging, and checkpointing."""
        train_losses = []
        val_losses = []
        val_ppls = []

        for epoch in range(1, self.epochs + 1):
            t0 = time.time()
            train_loss = self._train_one_epoch(epoch, wandb_run)
            val_loss, val_ppl = self._evaluate(self.val_loader)
            elapsed = time.time() - t0

            train_losses.append(train_loss)
            val_losses.append(val_loss)
            val_ppls.append(val_ppl)

            lr = self.scheduler.get_lr()
            print(
                f"Epoch {epoch:3d}/{self.epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val PPL: {val_ppl:.2f} | "
                f"LR: {lr:.2e} | "
                f"Time: {elapsed:.1f}s"
            )

            # WandB logging
            if wandb_run:
                wandb_run.log({
                    "epoch": epoch,
                    "train/loss": train_loss,
                    "val/loss": val_loss,
                    "val/perplexity": val_ppl,
                    "lr": lr,
                })

            # Checkpointing
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                self._save_checkpoint()
                print(f"  ↳ Best model saved (val_loss={val_loss:.4f}, ppl={val_ppl:.2f})")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    print(f"  ↳ Early stopping at epoch {epoch} (patience={self.patience})")
                    break

        # Load best model and run test
        self._load_checkpoint()
        test_loss, test_ppl = self._evaluate(self.test_loader)
        print(f"\n{'='*60}")
        print(f"Test Results: Loss: {test_loss:.4f} | PPL: {test_ppl:.2f}")
        print(f"{'='*60}")

        if wandb_run:
            wandb_run.log({"test/loss": test_loss, "test/perplexity": test_ppl})

        # Save results
        self._save_results(train_losses, val_losses, val_ppls, test_loss, test_ppl)

        # Upload to HF
        if hf_repo:
            self._upload_to_hf(hf_repo)

        return test_loss, test_ppl

    def evaluate(self):
        """Run evaluation on test set using best (or loaded) model."""
        test_loss, test_ppl = self._evaluate(self.test_loader)
        print(f"Test Results: Loss: {test_loss:.4f} | PPL: {test_ppl:.2f}")
        return test_loss, test_ppl

    # ──────────────────────────────────────────
    # Internal methods
    # ──────────────────────────────────────────
    def _train_one_epoch(self, epoch: int, wandb_run=None) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for batch_idx, batch in enumerate(self.train_loader):
            if self.model_name == "ssm":
                inputs, targets = batch
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                logits = self.model(inputs)  # (B, L, V)
            else:  # bilstm
                masked, labels, attn_mask = batch
                masked = masked.to(self.device)
                labels = labels.to(self.device)
                attn_mask = attn_mask.to(self.device)
                logits = self.model(masked, attn_mask)  # (B, L, V)
                targets = labels

            # Reshape for loss
            B, L, V = logits.shape
            loss = self.criterion(logits.reshape(B * L, V), targets.reshape(B * L))

            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

            self.optimizer.step()
            self.scheduler.step()

            total_loss += loss.item()
            n_batches += 1

            if (batch_idx + 1) % self.log_every == 0:
                avg = total_loss / n_batches
                ppl = math.exp(min(avg, 20))  # cap to avoid overflow
                if wandb_run:
                    wandb_run.log({
                        "train/batch_loss": loss.item(),
                        "train/batch_ppl": ppl,
                        "global_step": (epoch - 1) * len(self.train_loader) + batch_idx,
                    })

        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def _evaluate(self, loader: DataLoader):
        self.model.eval()
        total_loss = 0.0
        n_batches = 0

        for batch in loader:
            if self.model_name == "ssm":
                inputs, targets = batch
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                logits = self.model(inputs)
            else:
                masked, labels, attn_mask = batch
                masked = masked.to(self.device)
                labels = labels.to(self.device)
                attn_mask = attn_mask.to(self.device)
                logits = self.model(masked, attn_mask)
                targets = labels

            B, L, V = logits.shape
            loss = self.criterion(logits.reshape(B * L, V), targets.reshape(B * L))

            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        ppl = math.exp(min(avg_loss, 20))
        return avg_loss, ppl

    def _save_checkpoint(self):
        os.makedirs(os.path.dirname(self.best_model_path), exist_ok=True)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_loss": self.best_val_loss,
            "config": self.config,
        }, self.best_model_path)

    def _load_checkpoint(self):
        if os.path.exists(self.best_model_path):
            ckpt = torch.load(self.best_model_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state_dict"])
            print(f"[Trainer] Loaded best model from {self.best_model_path}")

    def _save_results(self, train_losses, val_losses, val_ppls, test_loss, test_ppl):
        """Save training summary and sample predictions to results file."""
        lines = []
        lines.append(f"{'='*60}")
        lines.append(f"Task 2 – {self.model_name.upper()} Results")
        lines.append(f"{'='*60}")
        lines.append("")
        lines.append("Training History:")
        for i, (tl, vl, vp) in enumerate(zip(train_losses, val_losses, val_ppls), 1):
            lines.append(f"  Epoch {i:3d} | Train Loss: {tl:.4f} | Val Loss: {vl:.4f} | Val PPL: {vp:.2f}")
        lines.append("")
        lines.append(f"Test Loss: {test_loss:.4f}")
        lines.append(f"Test Perplexity: {test_ppl:.2f}")
        lines.append("")

        # Sample predictions
        lines.append("Sample Predictions:")
        samples = self._generate_samples()
        for s in samples:
            lines.append(f"  {s}")

        os.makedirs(os.path.dirname(self.results_file), exist_ok=True)
        with open(self.results_file, "w") as f:
            f.write("\n".join(lines))
        print(f"[Trainer] Results saved to {self.results_file}")

    @torch.no_grad()
    def _generate_samples(self, n_samples: int = 5, max_len: int = 30) -> list:
        """Generate sample predictions for the results file."""
        self.model.eval()
        samples = []

        if self.model_name == "ssm":
            # Auto-regressive generation
            for _ in range(n_samples):
                # Start with a random word from vocab
                import random
                start_id = random.randint(5, min(100, len(self.vocab) - 1))
                input_ids = [start_id]
                for _ in range(max_len):
                    x = torch.tensor([input_ids], device=self.device)
                    logits = self.model(x)
                    probs = F.softmax(logits[0, -1] / 0.8, dim=-1)  # temperature
                    next_id = torch.multinomial(probs, 1).item()
                    if next_id == self.vocab.eos_id:
                        break
                    input_ids.append(next_id)
                tokens = self.vocab.decode(input_ids)
                samples.append(" ".join(tokens))
        else:  # bilstm MLM
            # Show fill-in-the-blank predictions
            for batch in self.test_loader:
                masked, labels, attn_mask = batch
                masked = masked[:n_samples].to(self.device)
                labels = labels[:n_samples].to(self.device)
                attn_mask = attn_mask[:n_samples].to(self.device)
                logits = self.model(masked, attn_mask)
                preds = logits.argmax(dim=-1)

                for i in range(min(n_samples, masked.size(0))):
                    mask_positions = (labels[i] != -100).nonzero(as_tuple=True)[0]
                    if len(mask_positions) == 0:
                        continue
                    pos = mask_positions[0].item()
                    start = max(0, pos - 3)
                    end = min(masked.size(1), pos + 4)

                    original_word = self.vocab.decode([labels[i, pos].item()])[0]
                    predicted_word = self.vocab.decode([preds[i, pos].item()])[0]
                    context = self.vocab.decode(masked[i, start:end].tolist())
                    samples.append(
                        f"Context: {' '.join(context)} | "
                        f"True: {original_word} | Pred: {predicted_word}"
                    )
                break

        return samples[:n_samples]

    def _upload_to_hf(self, hf_repo: str):
        """Upload best model checkpoint + vocab to HuggingFace."""
        if not HAS_HF:
            print("[Trainer] huggingface_hub not available. Skipping upload.")
            return
        try:
            api = HfApi()
            # Ensure repo exists
            try:
                api.create_repo(hf_repo, exist_ok=True, repo_type="model")
            except Exception:
                pass

            # Upload checkpoint
            api.upload_file(
                path_or_fileobj=self.best_model_path,
                path_in_repo=f"task2_{self.model_name}_best.pt",
                repo_id=hf_repo,
            )

            # Save and upload vocab
            vocab_path = os.path.join(self.output_dir, f"task2_{self.model_name}_vocab.txt")
            self.vocab.save(vocab_path)
            api.upload_file(
                path_or_fileobj=vocab_path,
                path_in_repo=f"task2_{self.model_name}_vocab.txt",
                repo_id=hf_repo,
            )

            # Upload config
            config_path = os.path.join(self.output_dir, f"task2_{self.model_name}_config.json")
            with open(config_path, "w") as f:
                json.dump(self.config, f, indent=2)
            api.upload_file(
                path_or_fileobj=config_path,
                path_in_repo=f"task2_{self.model_name}_config.json",
                repo_id=hf_repo,
            )

            print(f"[Trainer] Model uploaded to https://huggingface.co/{hf_repo}")
        except Exception as e:
            print(f"[Trainer] HF upload failed: {e}")
