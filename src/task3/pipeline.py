"""Task 3 – Error Correction Pipeline.

Combines a decryption model (Task 1 LSTM) with a language model
(Task 2 SSM or BiLSTM) to correct decryption errors on noisy cipher files.

Entry point: main(config_path, mode)
Called by the main.py registry for task3_bilstm and task3_ssm.
"""

import os
import sys
import yaml
import torch
import torch.nn.functional as F
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Local imports ──
from src.task1.models import CipherModel, build_model
from src.task1.dataset import load_pairs, split_pairs, CipherDataset, collate_fn
from src.task1.utils import (
    Vocabulary as CipherVocabulary,
    build_vocabularies,
    tokenize_cipher,
    tokenize_plain,
)
from src.task3.metrics import compute_all_metrics, levenshtein_distance
from src.task3.corrector import SSMCorrector, BiLSTMCorrector

# Task 2 model imports
from src.task2.task2_models import SSMModel, BiLSTMModel
from src.task2.task2_data import Vocabulary as LMVocabulary


# ════════════════════════════════════════════════════════════════════════
# HuggingFace loading utilities
# ════════════════════════════════════════════════════════════════════════

def _download_from_hf(repo_id: str, filename: str, local_dir: str = "checkpoints") -> str:
    """Download a file from HuggingFace Hub."""
    try:
        from huggingface_hub import hf_hub_download
        os.makedirs(local_dir, exist_ok=True)
        return hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=local_dir,
            token=os.environ.get("HF_TOKEN"),
        )
    except Exception as e:
        print(f"  [HF] Download failed for {filename}: {e}")
        return None


# ════════════════════════════════════════════════════════════════════════
# Core pipeline functions
# ════════════════════════════════════════════════════════════════════════

def _header(text, char="=", width=70):
    print(f"\n{char * width}")
    print(f"  {text}")
    print(f"{char * width}")


def _load_decryption_model(cfg: dict, device: str) -> tuple:
    """Load the Task 1 decryption model and vocabularies.

    Returns: (model, cipher_vocab, plain_vocab)
    """
    _header("LOADING DECRYPTION MODEL (Task 1 LSTM)", char="-")

    # Build vocabularies from data files
    plain_file = cfg["plain_file"]
    # Use cipher_00 (the original, non-noisy file) for vocabulary building
    cipher_file = cfg["cipher_files"][0]

    cipher_vocab, plain_vocab = build_vocabularies(
        plain_file, cipher_file, cfg.get("space_token", "9")
    )

    # Build model
    dec_cfg = cfg["decryption"]
    model_cfg = {
        "cipher_vocab_size": len(cipher_vocab),
        "plain_vocab_size": len(plain_vocab),
        "model": dec_cfg["model"],
    }
    model = build_model(model_cfg, cell_type=dec_cfg.get("cell_type", "lstm"), device=device)

    # Load checkpoint
    hf_cfg = cfg.get("huggingface", {})
    ckpt_dir = cfg.get("output", {}).get("checkpoint_dir", "checkpoints/task1")
    ckpt_filename = hf_cfg.get("decryption_checkpoint", "task1_lstm_best.pt")
    ckpt_path = os.path.join(ckpt_dir, ckpt_filename)

    # Try local first, then HuggingFace
    if not os.path.isfile(ckpt_path):
        if hf_cfg.get("enabled", False):
            print(f"  >> Downloading {ckpt_filename} from HuggingFace...")
            downloaded = _download_from_hf(hf_cfg["repo_id"], ckpt_filename, ckpt_dir)
            if downloaded:
                ckpt_path = downloaded
            else:
                print(f"  ERROR: Could not load decryption checkpoint.")
                return None, None, None
        else:
            print(f"  ERROR: Checkpoint not found at {ckpt_path}")
            return None, None, None

    # Load weights
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  >> Decryption model loaded: {total_params:,} parameters")
    print(f"  >> Cipher vocab: {len(cipher_vocab)} | Plain vocab: {len(plain_vocab)}")
    return model, cipher_vocab, plain_vocab


def _load_language_model(cfg: dict, device: str) -> tuple:
    """Load the Task 2 language model and vocabulary.

    Returns: (model, vocab)
    """
    lm_cfg = cfg["language_model"] # language model configuration
    lm_type = lm_cfg["type"] # type of language model (ssm or bilstm)

    _header(f"LOADING LANGUAGE MODEL (Task 2 {lm_type.upper()})", char="-")

    hf_cfg = cfg.get("huggingface", {}) # huggingface configuration
    ckpt_dir = cfg.get("output", {}).get("checkpoint_dir", "checkpoints/task2") # checkpoint directory

    # Load vocabulary
    vocab_filename = hf_cfg.get("lm_vocab", f"task2_{lm_type}_vocab.txt") # vocabulary filename
    vocab_path = os.path.join(ckpt_dir, vocab_filename) # vocabulary path

    if not os.path.isfile(vocab_path): # if vocabulary not found
        if hf_cfg.get("enabled", False): # if huggingface is enabled
            print(f"  >> Downloading {vocab_filename} from HuggingFace...")
            downloaded = _download_from_hf(hf_cfg["repo_id"], vocab_filename, ckpt_dir)
            if downloaded:
                vocab_path = downloaded
            else:
                print(f"  ERROR: Could not load LM vocabulary.")
                return None, None

    vocab = LMVocabulary.load(vocab_path) # load vocabulary
    print(f"  >> LM vocabulary loaded: {len(vocab)} tokens")

    # Build model
    mc = lm_cfg["model"] # model configuration
    if lm_type == "ssm": # if ssm model
        model = SSMModel(
            vocab_size=len(vocab),
            embedding_dim=mc.get("embedding_dim", 256),
            hidden_dim=mc.get("hidden_dim", 512),
            state_dim=mc.get("state_dim", 64),
            n_layers=mc.get("n_layers", 4),
            dropout=mc.get("dropout", 0.1),
            pad_id=vocab.pad_id, # padding token id, pad_id is required so the model can ignore padding tokens during training and inference.
        )
    else:  # bilstm
        model = BiLSTMModel(
            vocab_size=len(vocab),
            embed_dim=mc.get("embedding_dim", 256),
            hidden_dim=mc.get("hidden_dim", 512),
            n_layers=mc.get("n_layers", 2),
            dropout=mc.get("dropout", 0.15),
            pad_id=vocab.pad_id,
        )

    # Load checkpoint
    ckpt_filename = hf_cfg.get("lm_checkpoint", f"task2_{lm_type}_best.pt")
    ckpt_path = os.path.join(ckpt_dir, ckpt_filename)

    if not os.path.isfile(ckpt_path):
        if hf_cfg.get("enabled", False):
            print(f"  >> Downloading {ckpt_filename} from HuggingFace...")
            downloaded = _download_from_hf(hf_cfg["repo_id"], ckpt_filename, ckpt_dir)
            if downloaded:
                ckpt_path = downloaded
            else:
                print(f"  ERROR: Could not load LM checkpoint.")
                return None, None

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model = model.to(device)
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  >> LM model loaded: {total_params:,} parameters")
    return model, vocab


@torch.no_grad()
def _decrypt_file(
    model: CipherModel,
    cipher_file: str,
    plain_file: str,
    cipher_vocab: CipherVocabulary,
    plain_vocab: CipherVocabulary,
    cfg: dict,
    device: str,
    max_samples: int = None,
) -> tuple:
    """Decrypt a cipher file using the decryption model.

    Returns: (predicted_texts, reference_texts)
    """
    space_token = cfg.get("space_token", "9") 
    max_seq_len = cfg.get("data", {}).get("max_seq_len", 256)
    batch_size = cfg.get("data", {}).get("batch_size", 256)

    pairs = load_pairs(cipher_file, plain_file)
    if max_samples:
        pairs = pairs[:max_samples]
    
    dataset = CipherDataset(pairs, cipher_vocab, plain_vocab, max_seq_len, space_token) # HELLO → [8, 5, 12, 12, 15]

    from torch.utils.data import DataLoader
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=0, pin_memory=False,
    )

    model.eval()
    predicted_texts = []
    reference_texts = []

    for cipher_batch, plain_batch, lengths in tqdm(loader, desc="    decrypting", leave=False): # tqdm is used to show the progress of the decryption process.
        cipher_batch = cipher_batch.to(device) #GPU / CPU transfer
        lengths = lengths.to(device)
        predictions = model.predict(cipher_batch, lengths) # model.predict() is a method of the CipherModel class that is used to decrypt the cipher text.

        for i in range(cipher_batch.size(0)): # cipher_batch.size(0) is the number of samples in the batch.
            length = lengths[i].item()
            pred_str = "".join(plain_vocab.decode(predictions[i, :length].tolist()))
            ref_str = "".join(plain_vocab.decode(plain_batch[i, :length].tolist()))
            predicted_texts.append(pred_str)
            reference_texts.append(ref_str)

    return predicted_texts, reference_texts


def _run_correction(
    predicted_texts: list,
    corrector,
    desc: str = "correcting",
) -> list:
    """Apply language model correction to decrypted texts."""
    corrected = []
    for text in tqdm(predicted_texts, desc=f"    {desc}", leave=False):
        corrected.append(corrector.correct(text))
    return corrected


def _save_results(
    results: dict,
    output_path: str,
    lm_type: str,
):
    """Save all results to a text file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w") as f:
        f.write("=" * 70 + "\n")
        f.write(f"  TASK 3: ERROR CORRECTION RESULTS (LM = {lm_type.upper()})\n")
        f.write("=" * 70 + "\n\n")

        for cipher_name, data in results.items():
            f.write(f"\n{'─' * 70}\n")
            f.write(f"  Cipher: {cipher_name}\n")
            f.write(f"{'─' * 70}\n\n")

            for approach_name, metrics in data.items():
                if approach_name == "samples":
                    continue
                f.write(f"  [{approach_name}]\n")
                for key, value in metrics.items():
                    if isinstance(value, float):
                        f.write(f"    {key:30s}: {value:.6f}\n")
                    else:
                        f.write(f"    {key:30s}: {value}\n")
                f.write("\n")

        # Write sample predictions
        f.write(f"\n{'=' * 70}\n")
        f.write(f"  SAMPLE PREDICTIONS\n")
        f.write(f"{'=' * 70}\n\n")

        for cipher_name, data in results.items():
            if "samples" in data:
                f.write(f"\n  --- {cipher_name} ---\n")
                for i, (ref, dec, cor) in enumerate(data["samples"][:10]):
                    f.write(f"\n  Sample {i+1}:\n")
                    f.write(f"    Reference  : {ref[:120]}{'...' if len(ref) > 120 else ''}\n")
                    f.write(f"    Decrypted  : {dec[:120]}{'...' if len(dec) > 120 else ''}\n")
                    f.write(f"    Corrected  : {cor[:120]}{'...' if len(cor) > 120 else ''}\n")

    print(f"  >> Results saved to: {output_path}")


def _plot_results(results: dict, plots_dir: str, lm_type: str):
    """Generate comparison plots across noise levels."""
    os.makedirs(plots_dir, exist_ok=True)

    cipher_names = []
    dec_char_acc = []
    cor_char_acc = []
    dec_word_acc = []
    cor_word_acc = []
    dec_lev = []
    cor_lev = []
    dec_bleu = []
    cor_bleu = []
    dec_rouge1 = []
    cor_rouge1 = []

    for cipher_name, data in results.items():
        if cipher_name == "samples":
            continue
        cipher_names.append(cipher_name.replace("data/", "").replace(".txt", ""))

        dec_metrics = data.get("Decryption Only", {})
        cor_metrics = data.get(f"Decryption + {lm_type.upper()}", {})

        dec_char_acc.append(dec_metrics.get("character_accuracy", 0) * 100)
        cor_char_acc.append(cor_metrics.get("character_accuracy", 0) * 100)
        dec_word_acc.append(dec_metrics.get("word_accuracy", 0) * 100)
        cor_word_acc.append(cor_metrics.get("word_accuracy", 0) * 100)
        dec_lev.append(dec_metrics.get("avg_levenshtein", 0))
        cor_lev.append(cor_metrics.get("avg_levenshtein", 0))
        dec_bleu.append(dec_metrics.get("bleu", 0))
        cor_bleu.append(cor_metrics.get("bleu", 0))
        dec_rouge1.append(dec_metrics.get("rouge1_f1", 0))
        cor_rouge1.append(cor_metrics.get("rouge1_f1", 0))

    if not cipher_names:
        return

    x = range(len(cipher_names))
    width = 0.35

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f"Task 3: Error Correction – Decryption + {lm_type.upper()}", fontsize=14, fontweight="bold")

    # Character Accuracy
    ax = axes[0, 0]
    ax.bar([i - width/2 for i in x], dec_char_acc, width, label="Decryption Only", color="#e74c3c", alpha=0.8)
    ax.bar([i + width/2 for i in x], cor_char_acc, width, label=f"+{lm_type.upper()}", color="#2ecc71", alpha=0.8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Character Accuracy")
    ax.set_xticks(list(x))
    ax.set_xticklabels(cipher_names, rotation=45, ha="right")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")

    # Word Accuracy
    ax = axes[0, 1]
    ax.bar([i - width/2 for i in x], dec_word_acc, width, label="Decryption Only", color="#e74c3c", alpha=0.8)
    ax.bar([i + width/2 for i in x], cor_word_acc, width, label=f"+{lm_type.upper()}", color="#2ecc71", alpha=0.8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Word Accuracy")
    ax.set_xticks(list(x))
    ax.set_xticklabels(cipher_names, rotation=45, ha="right")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")

    # Levenshtein Distance
    ax = axes[0, 2]
    ax.bar([i - width/2 for i in x], dec_lev, width, label="Decryption Only", color="#e74c3c", alpha=0.8)
    ax.bar([i + width/2 for i in x], cor_lev, width, label=f"+{lm_type.upper()}", color="#2ecc71", alpha=0.8)
    ax.set_ylabel("Avg Levenshtein Distance")
    ax.set_title("Levenshtein Distance (lower is better)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(cipher_names, rotation=45, ha="right")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")

    # BLEU
    ax = axes[1, 0]
    ax.bar([i - width/2 for i in x], dec_bleu, width, label="Decryption Only", color="#e74c3c", alpha=0.8)
    ax.bar([i + width/2 for i in x], cor_bleu, width, label=f"+{lm_type.upper()}", color="#2ecc71", alpha=0.8)
    ax.set_ylabel("BLEU Score")
    ax.set_title("BLEU Score")
    ax.set_xticks(list(x))
    ax.set_xticklabels(cipher_names, rotation=45, ha="right")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")

    # ROUGE-1 F1
    ax = axes[1, 1]
    ax.bar([i - width/2 for i in x], dec_rouge1, width, label="Decryption Only", color="#e74c3c", alpha=0.8)
    ax.bar([i + width/2 for i in x], cor_rouge1, width, label=f"+{lm_type.upper()}", color="#2ecc71", alpha=0.8)
    ax.set_ylabel("ROUGE-1 F1")
    ax.set_title("ROUGE-1 F1 Score")
    ax.set_xticks(list(x))
    ax.set_xticklabels(cipher_names, rotation=45, ha="right")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")

    # Summary table
    ax = axes[1, 2]
    ax.axis("off")
    table_data = []
    for i, name in enumerate(cipher_names):
        table_data.append([
            name,
            f"{dec_char_acc[i]:.1f}%",
            f"{cor_char_acc[i]:.1f}%",
            f"{cor_char_acc[i] - dec_char_acc[i]:+.1f}%",
        ])
    table = ax.table(
        cellText=table_data,
        colLabels=["Cipher", "Dec Only", f"+{lm_type.upper()}", "Δ"],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.5)
    ax.set_title("Character Accuracy Summary", fontweight="bold")

    plt.tight_layout()
    plot_path = os.path.join(plots_dir, f"task3_{lm_type}_comparison.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"  >> Plot saved to: {plot_path}")


# ════════════════════════════════════════════════════════════════════════
# Main entry point
# ════════════════════════════════════════════════════════════════════════

def main(config_path: str, mode: str = "evaluate", task_name: str = None):
    """Task 3 pipeline entry point.

    Args:
        config_path: Path to YAML config file (bilstm.yaml or ssm.yaml).
        mode: 'evaluate' (default), 'train' (fine-tune), or 'both'.
        task_name: Name of the task being run (used for conditional logic).
    """
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # If task_name is task1_lstm, we only need the decryption model
    is_decryption_only = (task_name == "task1_lstm")
    
    lm_type = cfg["language_model"]["type"] if not is_decryption_only else "None"

    _header(f"TASK 3: {'DECRYPTION ONLY' if is_decryption_only else 'ERROR CORRECTION PIPELINE'}")
    print(f"  Config           : {config_path}")
    print(f"  Mode             : {mode}")
    print(f"  Device           : {device}")
    print(f"  Decryption Model : LSTM (Task 1)")
    if not is_decryption_only:
        print(f"  Language Model   : {lm_type.upper()} (Task 2)")
    else:
        print(f"  Running decryption-only baseline on noisy files.")

    if device == "cuda":
        print(f"  GPU              : {torch.cuda.get_device_name(0)}")

    # ── Load models ──
    dec_model, cipher_vocab, plain_vocab = _load_decryption_model(cfg, device)
    if dec_model is None:
        print("  ERROR: Failed to load decryption model. Exiting.")
        return

    lm_model = None
    lm_vocab = None
    corrector = None

    if not is_decryption_only:
        lm_model, lm_vocab = _load_language_model(cfg, device)
        if lm_model is None:
            print("  ERROR: Failed to load language model. Exiting.")
            return

        # ── Create corrector ──
        corr_cfg = cfg.get("correction", {})
        if lm_type == "ssm":
            corrector = SSMCorrector(
                model=lm_model, vocab=lm_vocab, device=device,
                lm_weight=corr_cfg.get("lm_weight", 0.6),
                confidence_threshold=corr_cfg.get("confidence_threshold", 0.5),
                top_k=corr_cfg.get("top_k", 10),
                context_window=corr_cfg.get("context_window", 128),
            )
        else:
            corrector = BiLSTMCorrector(
                model=lm_model, vocab=lm_vocab, device=device,
                lm_weight=corr_cfg.get("lm_weight", 0.6),
                confidence_threshold=corr_cfg.get("confidence_threshold", 0.5),
                top_k=corr_cfg.get("top_k", 10),
                context_window=corr_cfg.get("context_window", 128),
            )

    # ── Run evaluation across all cipher files ──
    if mode in ("evaluate", "both"):
        _header("RUNNING ERROR CORRECTION EVALUATION")

        results = {}
        all_cipher_files = cfg.get("cipher_files", [])
        max_samples = cfg.get("data", {}).get("max_eval_samples", None)

        for cipher_file in all_cipher_files:
            cipher_name = os.path.basename(cipher_file).replace(".txt", "")
            noise_level = cipher_name.split("_")[-1] if "_" in cipher_name else "0"

            _header(f"CIPHER: {cipher_name} (noise level {noise_level})", char="-")

            # Step 1: Decrypt
            print(f"\n  Step 1: Decrypting {cipher_file} (max_samples={max_samples or 'All'})...")
            predicted_texts, reference_texts = _decrypt_file(
                dec_model, cipher_file, cfg["plain_file"],
                cipher_vocab, plain_vocab, cfg, device,
                max_samples=max_samples,
            )
            print(f"  >> Decrypted {len(predicted_texts):,} sequences")

            # Step 2: Compute decryption-only metrics
            print(f"\n  Step 2: Computing decryption-only metrics...")
            dec_metrics = compute_all_metrics(predicted_texts, reference_texts)

            print(f"    Character Accuracy : {dec_metrics['character_accuracy']*100:.2f}%")
            print(f"    Word Accuracy      : {dec_metrics['word_accuracy']*100:.2f}%")
            print(f"    Avg Levenshtein    : {dec_metrics['avg_levenshtein']:.2f}")
            print(f"    BLEU               : {dec_metrics['bleu']:.4f}")
            print(f"    ROUGE-1 F1         : {dec_metrics['rouge1_f1']:.4f}")
            print(f"    ROUGE-2 F1         : {dec_metrics['rouge2_f1']:.4f}")
            print(f"    ROUGE-L F1         : {dec_metrics['rougeL_f1']:.4f}")

            cor_metrics = None
            corrected_texts = None

            if not is_decryption_only:
                # Step 3: Apply LM correction
                print(f"\n  Step 3: Applying {lm_type.upper()} correction...")
                corrected_texts = _run_correction(predicted_texts, corrector)

                # Step 4: Compute corrected metrics
                print(f"\n  Step 4: Computing corrected metrics...")
                cor_metrics = compute_all_metrics(corrected_texts, reference_texts)

                print(f"    Character Accuracy : {cor_metrics['character_accuracy']*100:.2f}%")
                print(f"    Word Accuracy      : {cor_metrics['word_accuracy']*100:.2f}%")
                print(f"    Avg Levenshtein    : {cor_metrics['avg_levenshtein']:.2f}")
                print(f"    BLEU               : {cor_metrics['bleu']:.4f}")
                print(f"    ROUGE-1 F1         : {cor_metrics['rouge1_f1']:.4f}")
                print(f"    ROUGE-2 F1         : {cor_metrics['rouge2_f1']:.4f}")
                print(f"    ROUGE-L F1         : {cor_metrics['rougeL_f1']:.4f}")

                # Print improvement
                char_delta = (cor_metrics['character_accuracy'] - dec_metrics['character_accuracy']) * 100
                word_delta = (cor_metrics['word_accuracy'] - dec_metrics['word_accuracy']) * 100
                bleu_delta = cor_metrics['bleu'] - dec_metrics['bleu']
                print(f"\n  Improvement:")
                print(f"    Char Accuracy Δ    : {char_delta:+.2f}%")
                print(f"    Word Accuracy Δ    : {word_delta:+.2f}%")
                print(f"    BLEU Δ             : {bleu_delta:+.4f}")

            # Store results
            results[cipher_file] = {
                "Decryption Only": dec_metrics,
                "samples": list(zip(
                    reference_texts[:10],
                    predicted_texts[:10],
                    corrected_texts[:10] if corrected_texts is not None else [None]*10,
                )),
            }
            if not is_decryption_only:
                results[cipher_file][f"Decryption + {lm_type.upper()}"] = cor_metrics

        # ── Save results ──
        output_cfg = cfg.get("output", {})
        results_file = output_cfg.get("results_file", f"outputs/results/task3_{lm_type}.txt")
        _save_results(results, results_file, lm_type)

        # ── Generate plots ──
        plots_dir = output_cfg.get("plots_dir", "outputs/plots")
        _plot_results(results, plots_dir, lm_type)

        # ── Print summary table ──
        _header("SUMMARY")
        print(f"\n  {'Cipher':<20} {'Dec Char%':>10} {'Cor Char%':>10} {'Δ':>8} {'Dec BLEU':>10} {'Cor BLEU':>10}")
        print(f"  {'─' * 68}")
        for cipher_file, data in results.items():
            name = os.path.basename(cipher_file)
            dec = data["Decryption Only"]
            cor = data[f"Decryption + {lm_type.upper()}"]
            delta = (cor['character_accuracy'] - dec['character_accuracy']) * 100
            print(f"  {name:<20} {dec['character_accuracy']*100:>9.2f}% {cor['character_accuracy']*100:>9.2f}% {delta:>+7.2f}% {dec['bleu']:>9.4f} {cor['bleu']:>9.4f}")

        _header("TASK 3 COMPLETE")

    if mode == "train":
        print("\n  [INFO] Fine-tuning mode is not required for Task 3.")
        print("  [INFO] Models were trained in Task 1 and Task 2.")
        print("  [INFO] Use --mode evaluate (default) to run the error correction pipeline.")
