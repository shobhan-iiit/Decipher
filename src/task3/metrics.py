"""Task 3 – Evaluation metrics for error correction.

Includes: character accuracy, word accuracy, Levenshtein distance,
BLEU score, and ROUGE-1/2/L scores.
All implemented from scratch (no external NLP metric libraries required).
"""

from collections import Counter
from typing import List


# ════════════════════════════════════════════════════════════════════════
# Levenshtein distance
# ════════════════════════════════════════════════════════════════════════

def levenshtein_distance(s1: str, s2: str) -> int:
    """Compute edit distance between two strings."""
    m, n = len(s1), len(s2)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            temp = dp[j]
            dp[j] = prev if s1[i - 1] == s2[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = temp
    return dp[n]


# ════════════════════════════════════════════════════════════════════════
# Character & word accuracy
# ════════════════════════════════════════════════════════════════════════

def character_accuracy(pred: str, ref: str) -> float:
    """Character-level accuracy between prediction and reference."""
    if not ref:
        return 1.0 if not pred else 0.0
    matches = sum(p == r for p, r in zip(pred, ref))
    return matches / len(ref)


def word_accuracy(pred: str, ref: str) -> float:
    """Word-level accuracy between prediction and reference."""
    pred_words = pred.split()
    ref_words = ref.split()
    if not ref_words:
        return 1.0 if not pred_words else 0.0
    matches = sum(p == r for p, r in zip(pred_words, ref_words))
    total = max(len(ref_words), len(pred_words))
    return matches / total


# ════════════════════════════════════════════════════════════════════════
# BLEU score (from scratch)
# ════════════════════════════════════════════════════════════════════════

def _ngrams(tokens: List[str], n: int) -> Counter:
    """Extract n-grams from token list."""
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def bleu_score(prediction: str, reference: str, max_n: int = 4) -> float:
    """Compute corpus-level BLEU score (single reference).

    Uses brevity penalty and clipped n-gram precision up to max_n.
    """
    pred_tokens = prediction.split()
    ref_tokens = reference.split()

    if not pred_tokens or not ref_tokens:
        return 0.0

    # Brevity penalty
    bp = min(1.0, len(pred_tokens) / len(ref_tokens)) if len(pred_tokens) < len(ref_tokens) else 1.0
    import math
    if len(pred_tokens) < len(ref_tokens):
        bp = math.exp(1 - len(ref_tokens) / max(len(pred_tokens), 1))

    # Clipped n-gram precision
    log_precisions = []
    for n in range(1, max_n + 1):
        pred_ng = _ngrams(pred_tokens, n)
        ref_ng = _ngrams(ref_tokens, n)
        if not pred_ng:
            log_precisions.append(-float("inf"))
            continue
        clipped = sum(min(count, ref_ng.get(ng, 0)) for ng, count in pred_ng.items())
        total = sum(pred_ng.values())
        precision = clipped / total if total > 0 else 0.0
        log_precisions.append(math.log(precision + 1e-10))

    avg_log_precision = sum(log_precisions) / max_n
    return bp * math.exp(avg_log_precision)


def corpus_bleu(predictions: List[str], references: List[str], max_n: int = 4) -> float:
    """Compute BLEU over a corpus of prediction-reference pairs."""
    import math
    if not predictions or not references:
        return 0.0

    total_clipped = [0] * max_n
    total_count = [0] * max_n
    pred_len = 0
    ref_len = 0

    for pred, ref in zip(predictions, references):
        pred_tokens = pred.split()
        ref_tokens = ref.split()
        pred_len += len(pred_tokens)
        ref_len += len(ref_tokens)

        for n in range(1, max_n + 1):
            pred_ng = _ngrams(pred_tokens, n)
            ref_ng = _ngrams(ref_tokens, n)
            for ng, count in pred_ng.items():
                total_clipped[n - 1] += min(count, ref_ng.get(ng, 0))
                total_count[n - 1] += count

    # Brevity penalty
    if pred_len < ref_len:
        bp = math.exp(1 - ref_len / max(pred_len, 1))
    else:
        bp = 1.0

    log_precisions = []
    for n in range(max_n):
        if total_count[n] == 0:
            log_precisions.append(-float("inf"))
        else:
            log_precisions.append(math.log((total_clipped[n] + 1e-10) / total_count[n]))

    return bp * math.exp(sum(log_precisions) / max_n)


# ════════════════════════════════════════════════════════════════════════
# ROUGE scores (from scratch)
# ════════════════════════════════════════════════════════════════════════

def _lcs_length(x: List[str], y: List[str]) -> int:
    """Compute length of Longest Common Subsequence."""
    m, n = len(x), len(y)
    if m == 0 or n == 0:
        return 0
    # Space-optimised DP
    prev = [0] * (n + 1)
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if x[i - 1] == y[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev, curr = curr, [0] * (n + 1)
    return prev[n]


def rouge_n(prediction: str, reference: str, n: int = 1) -> dict:
    """Compute ROUGE-N (precision, recall, f1)."""
    pred_tokens = prediction.split()
    ref_tokens = reference.split()

    pred_ng = _ngrams(pred_tokens, n)
    ref_ng = _ngrams(ref_tokens, n)

    if not ref_ng:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    overlap = sum(min(pred_ng.get(ng, 0), count) for ng, count in ref_ng.items())
    precision = overlap / sum(pred_ng.values()) if pred_ng else 0.0
    recall = overlap / sum(ref_ng.values())
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {"precision": precision, "recall": recall, "f1": f1}


def rouge_l(prediction: str, reference: str) -> dict:
    """Compute ROUGE-L using LCS."""
    pred_tokens = prediction.split()
    ref_tokens = reference.split()

    if not ref_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    lcs = _lcs_length(pred_tokens, ref_tokens)
    precision = lcs / len(pred_tokens) if pred_tokens else 0.0
    recall = lcs / len(ref_tokens)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {"precision": precision, "recall": recall, "f1": f1}


# ════════════════════════════════════════════════════════════════════════
# Aggregate metrics over a corpus
# ════════════════════════════════════════════════════════════════════════

def compute_all_metrics(
    predictions: List[str],
    references: List[str],
) -> dict:
    """Compute all metrics over paired predictions and references.

    Returns dict with:
      character_accuracy, word_accuracy, avg_levenshtein,
      bleu, rouge1_f1, rouge2_f1, rougeL_f1
    """
    total_char_acc = 0.0
    total_word_acc = 0.0
    total_lev = 0.0
    total_r1 = {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    total_r2 = {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    total_rl = {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    n = len(predictions)

    for pred, ref in zip(predictions, references):
        total_char_acc += character_accuracy(pred, ref)
        total_word_acc += word_accuracy(pred, ref)
        total_lev += levenshtein_distance(pred, ref)

        r1 = rouge_n(pred, ref, n=1)
        r2 = rouge_n(pred, ref, n=2)
        rl = rouge_l(pred, ref)
        for key in ("precision", "recall", "f1"):
            total_r1[key] += r1[key]
            total_r2[key] += r2[key]
            total_rl[key] += rl[key]

    n = max(n, 1)
    bleu = corpus_bleu(predictions, references)

    return {
        "character_accuracy": total_char_acc / n,
        "word_accuracy": total_word_acc / n,
        "avg_levenshtein": total_lev / n,
        "bleu": bleu,
        "rouge1_precision": total_r1["precision"] / n,
        "rouge1_recall": total_r1["recall"] / n,
        "rouge1_f1": total_r1["f1"] / n,
        "rouge2_precision": total_r2["precision"] / n,
        "rouge2_recall": total_r2["recall"] / n,
        "rouge2_f1": total_r2["f1"] / n,
        "rougeL_precision": total_rl["precision"] / n,
        "rougeL_recall": total_rl["recall"] / n,
        "rougeL_f1": total_rl["f1"] / n,
    }
