"""Vocabulary and tokenization for cipher-to-plain decryption.

Cipher encoding rules (discovered from data analysis):
  - space      -> single digit '9'
  - any letter -> two-digit code (00-56 range)

After tokenizing, cipher and plain sequences have the SAME length,
so decryption is a token-by-token classification task.
"""

import json
import os


def tokenize_cipher(cipher_str: str, space_token: str = "9") -> list[str]:
    """Convert raw cipher digit string into list of tokens.
    '9' -> ['9'] (space), otherwise 2-digit chunks.
    Example: '31189' -> ['31', '18', '9']
    """
    tokens = []
    i = 0
    while i < len(cipher_str):
        if cipher_str[i] == space_token:
            tokens.append(space_token)
            i += 1
        else:
            tokens.append(cipher_str[i : i + 2])
            i += 2
    return tokens


def tokenize_plain(plain_str: str) -> list[str]:
    """Split plain string into individual characters."""
    return list(plain_str)


class Vocabulary:
    """Bidirectional token <-> index mapping. Index 0 = <PAD>."""
    # PAD_TOKEN is a special token used for padding sequences to the same length.
    PAD_TOKEN = "<PAD>" 
    PAD_IDX = 0

    def __init__(self):
        self.token2idx: dict[str, int] = {self.PAD_TOKEN: self.PAD_IDX}
        self.idx2token: dict[int, str] = {self.PAD_IDX: self.PAD_TOKEN}

    def add_token(self, token: str) -> int:
        if token not in self.token2idx:
            idx = len(self.token2idx)
            self.token2idx[token] = idx
            self.idx2token[idx] = token
        return self.token2idx[token]

    def __len__(self) -> int:
        return len(self.token2idx)

    def encode(self, tokens: list[str]) -> list[int]:
        """Convert token list to list of indices. Fallback to PAD for unknown tokens."""
        return [self.token2idx.get(t, self.PAD_IDX) for t in tokens]

    def decode(self, indices: list[int]) -> list[str]:
        return [self.idx2token[i] for i in indices if i != self.PAD_IDX]

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.token2idx, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Vocabulary":
        vocab = cls()
        with open(path) as f:
            vocab.token2idx = json.load(f)
        vocab.idx2token = {int(i): t for t, i in vocab.token2idx.items()}
        return vocab


# build tokens to inices
def build_vocabularies(
    plain_file: str, cipher_file: str, space_token: str = "9"
) -> tuple["Vocabulary", "Vocabulary"]:
    """Scan both files and build cipher_vocab, plain_vocab."""
    cipher_vocab = Vocabulary()
    plain_vocab = Vocabulary()

    with open(cipher_file) as cf, open(plain_file) as pf:
        for cl, pl in zip(cf, pf):
            cl, pl = cl.strip(), pl.strip()
            if not cl or not pl:
                continue
            for t in tokenize_cipher(cl, space_token):
                cipher_vocab.add_token(t)
            for t in tokenize_plain(pl):
                plain_vocab.add_token(t)

    print(f"  >> Vocabularies built  --  cipher: {len(cipher_vocab)} tokens  |  plain: {len(plain_vocab)} tokens")
    return cipher_vocab, plain_vocab