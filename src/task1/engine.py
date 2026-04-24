"""Training and evaluation engine for Task 1 — Cipher Decryption.

Detailed logging at every step:
  - Per-epoch: training loss, training accuracy, validation loss, validation accuracy
  - Sample predictions printed during training and validation
  - Full metric evaluation with character accuracy, word accuracy, Levenshtein distance
"""

import os
import time
import torch
import torch.nn as nn
from tqdm import tqdm

from src.task1.metrics import levenshtein_distance


# ════════════════════════════════════════════════════════════════════════════
# Training — one epoch
# ════════════════════════════════════════════════════════════════════════════


def train_one_epoch(model, loader, optimizer, criterion, device, clip_grad,
                    plain_vocab=None, epoch=0):
    """Train for one epoch.

    Returns (average_loss, character_accuracy).
    Prints sample predictions during training for visual verification.
    """
    model.train()
    total_loss = 0.0
    total_tokens = 0
    correct_tokens = 0
    num_batches = len(loader)
    sample_interval = max(num_batches // 3, 1)
    start_time = time.time()

    for batch_idx, (cipher, plain, lengths) in enumerate(tqdm(loader, desc="  training", leave=False)):
        cipher = cipher.to(device)
        plain = plain.to(device)
        lengths = lengths.to(device)

        logits = model(cipher, lengths)
        batch_size, seq_len, vocab_size = logits.shape
        loss = criterion(logits.view(batch_size * seq_len, vocab_size), plain.view(batch_size * seq_len))

        optimizer.zero_grad() # Clear previous gradients
        loss.backward() # Compute gradients
        nn.utils.clip_grad_norm_(model.parameters(), clip_grad) # Clip gradients to prevent exploding gradients
        optimizer.step() # Update weights

        mask = plain != 0 # Create a mask to ignore padding tokens
        non_pad_count = mask.sum().item()
        total_loss += loss.item() * non_pad_count # Accumulate loss weighted by the number of non-padding tokens
        total_tokens += non_pad_count # Count non-padding tokens
        predictions = logits.argmax(dim=-1) # Get predicted tokens
        correct_tokens += (predictions[mask] == plain[mask]).sum().item() # Count correct predictions

        # Print sample prediction mid-training
        if plain_vocab is not None and (batch_idx + 1) % sample_interval == 0:
            _print_sample(predictions, plain, lengths, plain_vocab,
                          tag=f"Epoch {epoch}  Batch {batch_idx+1}/{num_batches}")

    elapsed = time.time() - start_time
    average_loss = total_loss / max(total_tokens, 1)
    character_accuracy = correct_tokens / max(total_tokens, 1)
    print(f"  >> Training done in {elapsed:.1f}s  |  tokens processed: {total_tokens:,}")
    return average_loss, character_accuracy


# ════════════════════════════════════════════════════════════════════════════
# Validation
# ════════════════════════════════════════════════════════════════════════════


@torch.no_grad()
def validate(model, loader, criterion, device, plain_vocab=None, print_samples=False):
    """Validate model. Returns (average_loss, character_accuracy)."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    correct_tokens = 0
    printed = False

    for cipher, plain, lengths in tqdm(loader, desc="  validating", leave=False):
        cipher = cipher.to(device)
        plain = plain.to(device)
        lengths = lengths.to(device)

        logits = model(cipher, lengths)
        batch_size, seq_len, vocab_size = logits.shape
        loss = criterion(logits.view(batch_size * seq_len, vocab_size), plain.view(batch_size * seq_len))
        predictions = logits.argmax(dim=-1)
        mask = plain != 0

        non_pad_count = mask.sum().item()
        total_loss += loss.item() * non_pad_count
        total_tokens += non_pad_count
        correct_tokens += (predictions[mask] == plain[mask]).sum().item()

        if print_samples and plain_vocab is not None and not printed:
            _print_sample(predictions, plain, lengths, plain_vocab, tag="Validation Sample")
            printed = True

    average_loss = total_loss / max(total_tokens, 1)
    character_accuracy = correct_tokens / max(total_tokens, 1)
    return average_loss, character_accuracy


# ════════════════════════════════════════════════════════════════════════════
# Full Evaluation (all 3 metrics)
# ════════════════════════════════════════════════════════════════════════════


@torch.no_grad()
def evaluate_full(model, loader, plain_vocab, device):
    """Full evaluation: character accuracy, word accuracy, Levenshtein distance.

    Returns (metrics_dict, sample_pairs_list).
    """
    model.eval()
    total_chars = correct_chars = 0
    total_words = correct_words = 0
    total_levenshtein = total_samples = 0
    sample_pairs = []

    for cipher, plain, lengths in tqdm(loader, desc="  evaluating", leave=False):
        cipher = cipher.to(device)
        plain = plain.to(device)
        lengths = lengths.to(device)
        predictions = model.predict(cipher, lengths)

        for i in range(cipher.size(0)):
            length = lengths[i].item()
            pred_string = "".join(plain_vocab.decode(predictions[i, :length].tolist()))
            target_string = "".join(plain_vocab.decode(plain[i, :length].tolist()))

            total_chars += len(target_string)
            correct_chars += sum(p == t for p, t in zip(pred_string, target_string))

            pred_words = pred_string.split()
            target_words = target_string.split()
            for pw, tw in zip(pred_words, target_words):
                total_words += 1
                correct_words += (pw == tw)
            total_words += abs(len(pred_words) - len(target_words))

            total_levenshtein += levenshtein_distance(pred_string, target_string)
            total_samples += 1

            if len(sample_pairs) < 100:
                sample_pairs.append((pred_string, target_string))

    metrics = {
        "character_accuracy": correct_chars / max(total_chars, 1),
        "word_accuracy": correct_words / max(total_words, 1),
        "average_levenshtein_distance": total_levenshtein / max(total_samples, 1),
        "total_characters_evaluated": total_chars,
        "total_words_evaluated": total_words,
        "total_sequences_evaluated": total_samples,
    }
    return metrics, sample_pairs


# ════════════════════════════════════════════════════════════════════════════
# Print sample prediction
# ════════════════════════════════════════════════════════════════════════════


def _print_sample(predictions, plain, lengths, plain_vocab, tag="Sample"):
    """Print one prediction vs target for visual verification."""
    idx = 0
    length = lengths[idx].item()
    pred_str = "".join(plain_vocab.decode(predictions[idx, :length].tolist()))
    target_str = "".join(plain_vocab.decode(plain[idx, :length].tolist()))
    matches = sum(p == t for p, t in zip(pred_str, target_str))
    sample_acc = matches / max(len(target_str), 1)

    print(f"\n  ========== {tag}  (sample accuracy: {sample_acc*100:.1f}%) ==========")
    print(f"  TARGET    >> {target_str[:150]}{'...' if len(target_str) > 150 else ''}")
    print(f"  PREDICTED >> {pred_str[:150]}{'...' if len(pred_str) > 150 else ''}")
    print(f"  {'=' * 66}\n")


# ════════════════════════════════════════════════════════════════════════════
# Save results to file
# ════════════════════════════════════════════════════════════════════════════


def save_results(metrics, sample_pairs, path):
    """Write metrics and sample predictions to output text file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("  EVALUATION RESULTS\n")
        f.write("=" * 60 + "\n\n")
        f.write("--- Metrics ---\n")
        for key, value in metrics.items():
            if isinstance(value, float):
                f.write(f"  {key}: {value:.6f}\n")
            else:
                f.write(f"  {key}: {value}\n")

        if sample_pairs:
            f.write(f"\n{'=' * 60}\n")
            f.write(f"  SAMPLE PREDICTIONS (first {min(50, len(sample_pairs))})\n")
            f.write(f"{'=' * 60}\n\n")
            for i, (pred, target) in enumerate(sample_pairs[:50]):
                matches = sum(p == t for p, t in zip(pred, target))
                acc = matches / max(len(target), 1)
                f.write(f"--- Sample {i+1} (character accuracy: {acc*100:.1f}%) ---\n")
                f.write(f"  TARGET    : {target}\n")
                f.write(f"  PREDICTED : {pred}\n\n")
    print(f"  >> Results saved to: {path}")