"""
Task 2 – Data utilities for NWP (SSM) and MLM (BiLSTM).
Builds word-level vocabulary and provides PyTorch Dataset classes.
"""

import os
import random
from collections import Counter
from typing import List, Tuple, Optional

import torch
from torch.utils.data import Dataset


# ──────────────────────────────────────────────
# Special tokens
# ──────────────────────────────────────────────
PAD_TOKEN = "<PAD>" #padding token
UNK_TOKEN = "<UNK>" #unknown word
SOS_TOKEN = "<SOS>" #start of sentence
EOS_TOKEN = "<EOS>" #end of sentence
MASK_TOKEN = "<MASK>" #mask token

SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN, MASK_TOKEN]


# ──────────────────────────────────────────────
# Vocabulary
# ──────────────────────────────────────────────
class Vocabulary:
    """Word-level vocabulary with special tokens."""

    def __init__(self, max_vocab: int = 15_000, min_freq: int = 2):
        self.max_vocab = max_vocab
        self.min_freq = min_freq
        self.word2idx: dict[str, int] = {}
        self.idx2word: list[str] = []
        self._built = False

    def build(self, sentences: List[List[str]]) -> "Vocabulary":
        counter: Counter = Counter() # I:2, love:2, NLP:1, AI:1
        for sent in sentences:
            counter.update(sent)

        # add specials first
        for tok in SPECIAL_TOKENS:
            self._add(tok)

        # add most frequent words
        for word, freq in counter.most_common(self.max_vocab - len(SPECIAL_TOKENS)):
            if freq < self.min_freq:
                break
            self._add(word)

        self._built = True
        return self

    def encode(self, tokens: List[str]) -> List[int]:
        unk = self.word2idx[UNK_TOKEN]
        return [self.word2idx.get(t, unk) for t in tokens] #"I love NLP" → [5, 10, 23]

    def decode(self, ids: List[int]) -> List[str]:
        return [self.idx2word[i] if i < len(self.idx2word) else UNK_TOKEN for i in ids]

    def __len__(self) -> int:
        return len(self.idx2word)

    @property
    def pad_id(self) -> int:
        return self.word2idx[PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.word2idx[UNK_TOKEN]

    @property
    def mask_id(self) -> int:
        return self.word2idx[MASK_TOKEN]

    @property
    def sos_id(self) -> int:
        return self.word2idx[SOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.word2idx[EOS_TOKEN]

    def _add(self, word: str):
        if word not in self.word2idx:
            self.word2idx[word] = len(self.idx2word)
            self.idx2word.append(word)

    def save(self, path: str):
        with open(path, "w") as f:
            for w in self.idx2word:
                f.write(w + "\n")

    @classmethod
    def load(cls, path: str) -> "Vocabulary":
        vocab = cls()
        with open(path) as f:
            for line in f:
                vocab._add(line.strip())
        vocab._built = True
        return vocab


# ──────────────────────────────────────────────
# Corpus loader
# ──────────────────────────────────────────────
def load_corpus(path: str) -> List[List[str]]:
    """Load plain.txt → list of tokenised sentences (lowercased, split on whitespace)."""
    sentences: List[List[str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                sentences.append(line.lower().split())
    return sentences


def split_data(
    sentences: List[List[str]],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[List[str]], List[List[str]], List[List[str]]]:
    """Split sentences into train / val / test."""
    rng = random.Random(seed)
    indices = list(range(len(sentences)))
    rng.shuffle(indices)
    n = len(sentences)
    t1 = int(n * train_ratio)
    t2 = int(n * (train_ratio + val_ratio))
    train = [sentences[i] for i in indices[:t1]]
    val = [sentences[i] for i in indices[t1:t2]]
    test = [sentences[i] for i in indices[t2:]]
    return train, val, test


# ──────────────────────────────────────────────
# NWP Dataset  (for SSM)
# ──────────────────────────────────────────────
class NWPDataset(Dataset):
    """
    Next-Word-Prediction dataset.
    Concatenates all sentences with <EOS> separators, then creates
    overlapping windows for better context coverage.
    Returns (input, target) where target = input shifted by 1.
    """

    def __init__(self, sentences: List[List[str]], vocab: Vocabulary, seq_len: int = 128): # 128 is the default sequence length (window size).
        self.seq_len = seq_len
        self.vocab = vocab

        # flatten all sentences into one long token-id stream

        # I love NLP → [1,2,3]
        # I love AI → [1,2,4]
        # → [1,2,3,EOS,1,2,4,EOS]   

        ids: List[int] = []
        for sent in sentences:
            ids.extend(vocab.encode(sent))
            ids.append(vocab.eos_id)

            

        # overlapping windows: stride = seq_len // 2 for 2x more training data(more context)
        
        # [1,2,3,EOS,1,2,4,EOS]
        # seq_len = 4
        # stride = 2
        # i = 0: [1,2,3,EOS] → input, [2,3,EOS,1] → target
        # i = 2: [3,EOS,1,2] → input, [EOS,1,2,4] → target
        # i = 4: [1,2,4,EOS] → input, [2,4,EOS,EOS] → target
        
        
        self.data: List[torch.Tensor] = []  # List to store the training data
        stride = max(seq_len // 2, 1) # Stride is set to half the sequence length to create overlapping windows
        for i in range(0, len(ids) - seq_len, stride): # Iterate through the flattened token ids
            chunk = ids[i : i + seq_len + 1] # Create a chunk of seq_len + 1 tokens
            if len(chunk) == seq_len + 1: # If the chunk has seq_len + 1 tokens
                self.data.append(torch.tensor(chunk, dtype=torch.long)) # Append the chunk to the list of training data

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        chunk = self.data[idx]
        return chunk[:-1], chunk[1:]  # input, target


# ──────────────────────────────────────────────
# MLM Dataset  (for BiLSTM)
# ──────────────────────────────────────────────
class MLMDataset(Dataset):
    """
    Masked-Language-Modeling dataset.
    Concatenates corpus into fixed-length chunks with overlap.
    Randomly masks ~15% of non-special tokens.
    Returns (masked_input, labels, attention_mask).
    Labels = -100 for non-masked positions (ignored in CE loss).
    """

    def __init__(
        self,
        sentences: List[List[str]],
        vocab: Vocabulary,
        seq_len: int = 128,
        mask_prob: float = 0.15,
    ):
        self.vocab = vocab
        self.seq_len = seq_len
        self.mask_prob = mask_prob

        # Encode all sentences, concatenate into overlapping chunks
        all_ids: List[int] = []
        for sent in sentences:
            all_ids.extend(vocab.encode(sent))
            all_ids.append(vocab.eos_id)

        stride = max(seq_len // 2, 1)
        self.chunks: List[torch.Tensor] = []
        for i in range(0, len(all_ids) - seq_len + 1, stride):
            chunk = all_ids[i : i + seq_len]
            if len(chunk) == seq_len:
                self.chunks.append(torch.tensor(chunk, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.chunks) # number of samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        original = self.chunks[idx].clone() # [1,2,3,4,5]
        masked = original.clone() # [1,2,3,4,5]
        labels = torch.full_like(original, -100)  # ignore index ,,,,,labels = [-100, 10, -100, -100]
        # Model only learns at masked positions
        attn_mask = (original != self.vocab.pad_id).long() # [1,1,1,1,1]

        for i in range(len(original)): # iterate through the sequence
            tok = original[i].item() # get the token id
            if tok in (self.vocab.pad_id, self.vocab.eos_id, self.vocab.sos_id):
                continue
            if random.random() < self.mask_prob: # mask 15% of the tokens
                labels[i] = original[i]
                r = random.random() # random number between 0 and 1
                if r < 0.8: # 80% of the time, replace with mask token
                    masked[i] = self.vocab.mask_id
                elif r < 0.9: # 10% of the time, replace with random token
                    masked[i] = random.randint(len(SPECIAL_TOKENS), len(self.vocab) - 1)
                # else keep original (10%)

        return masked, labels, attn_mask


# ──────────────────────────────────────────────
# Helper: build everything from config
# ──────────────────────────────────────────────
def build_datasets(
    data_file: str,
    model_name: str,
    seq_len: int = 128,
    max_vocab: int = 15_000,
    min_freq: int = 2,
    mask_prob: float = 0.15,
):
    """
    Convenience function: load corpus → build vocab → create datasets.
    Returns (vocab, train_ds, val_ds, test_ds).
    """
    sentences = load_corpus(data_file)
    train_sents, val_sents, test_sents = split_data(sentences)

    vocab = Vocabulary(max_vocab=max_vocab, min_freq=min_freq)
    vocab.build(train_sents)  # build vocab on training data only

    # Report UNK rate for training data
    total_tokens = sum(len(s) for s in train_sents)
    unk_tokens = sum(1 for s in train_sents for w in s if w not in vocab.word2idx)
    unk_rate = unk_tokens / max(total_tokens, 1) * 100

    print(f"[Data] Vocab size: {len(vocab):,} (UNK rate: {unk_rate:.1f}%)")
    print(f"[Data] Train: {len(train_sents):,} | Val: {len(val_sents):,} | Test: {len(test_sents):,} sentences")

    if model_name == "ssm":
        train_ds = NWPDataset(train_sents, vocab, seq_len)
        val_ds = NWPDataset(val_sents, vocab, seq_len)
        test_ds = NWPDataset(test_sents, vocab, seq_len)
    else:  # bilstm
        train_ds = MLMDataset(train_sents, vocab, seq_len, mask_prob)
        val_ds = MLMDataset(val_sents, vocab, seq_len, mask_prob)
        test_ds = MLMDataset(test_sents, vocab, seq_len, mask_prob)

    print(f"[Data] Train: {len(train_ds):,} | Val: {len(val_ds):,} | Test: {len(test_ds):,} chunks")
    return vocab, train_ds, val_ds, test_ds
