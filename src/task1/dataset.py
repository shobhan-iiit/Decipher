"""Dataset for cipher decryption — token-level classification.

Each cipher token maps 1:1 to a plain character after proper tokenization.
"""

import random
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

from src.task1.utils import Vocabulary, build_vocabularies, tokenize_cipher, tokenize_plain


def load_pairs(cipher_file: str, plain_file: str) -> list[tuple[str, str]]:
    pairs = []
    with open(cipher_file) as cf, open(plain_file) as pf:
        for cl, pl in zip(cf, pf):
            c, p = cl.strip(), pl.strip() #remove leading and trailing spaces
            if c and p:
                pairs.append((c, p)) # pairs = [("311994523", "hi th"), ("881945", "ok")]
    print(f"  >> Loaded {len(pairs):,} cipher-plain pairs from disk.")
    return pairs #  This function creates aligned cipher-plaintext pairs.


def split_pairs(pairs, train_ratio, val_ratio, seed=42):
    random.seed(seed)
    data = pairs.copy()
    random.shuffle(data)
    n = len(data)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train = data[:n_train]
    val = data[n_train : n_train + n_val]
    test = data[n_train + n_val :]
    print(f"  >> Dataset split  --  train: {len(train):,}  |  val: {len(val):,}  |  test: {len(test):,}")
    return train, val, test


# for each smaple tokenize cipher , tokenize plain, align lengths, convert to tensor

class CipherDataset(Dataset):
    def __init__(self, pairs, cipher_vocab, plain_vocab, max_len, space_token="9"):
        self.samples = []
        skipped = 0
        for cipher_str, plain_str in pairs:
            c_tok = tokenize_cipher(cipher_str, space_token)[:max_len]
            p_tok = tokenize_plain(plain_str)[:max_len] # cipher: "311994523" → ["31","19","9","45","23"] plain:  "hi th"     → ["h","i"," ","t","h"]
            min_len = min(len(c_tok), len(p_tok))
            if min_len == 0:
                skipped += 1
                continue # avoid bad data
            c_tok, p_tok = c_tok[:min_len], p_tok[:min_len] # truncate to the minimum length
            c_ids = torch.tensor(cipher_vocab.encode(c_tok), dtype=torch.long) # c_ids = [1,2,3,4,5] , p_ids = [1,2,3,4,1]
            p_ids = torch.tensor(plain_vocab.encode(p_tok), dtype=torch.long)
            self.samples.append((c_ids, p_ids, min_len)) #( tensor([1,2,3,4,5]), tensor([1,2,3,4,1]), 5 )
        if skipped > 0:
            print(f"  >> Skipped {skipped} empty/invalid pairs during dataset construction.")

    def __len__(self):
        return len(self.samples) 

    def __getitem__(self, idx):
        return self.samples[idx]




def collate_fn(batch):
    cipher_seqs, plain_seqs, lengths = zip(*batch)
    cipher_pad = pad_sequence(cipher_seqs, batch_first=True, padding_value=0)
    plain_pad = pad_sequence(plain_seqs, batch_first=True, padding_value=0)
    lengths = torch.tensor(lengths, dtype=torch.long)
    return cipher_pad, plain_pad, lengths
# Collate function pads sequences so they can be processed in batches.
# batch = [
#  ([1,2,3,4,5], [1,2,3,4,1], 5),
#  ([6,7],       [2,3],       2)
# ]

# cipher_pad =
# [
#  [1,2,3,4,5],
#  [6,7,0,0,0]
# ]

def get_dataloaders(cfg):
    """Build vocabularies and return train/val/test DataLoaders."""
    cipher_vocab, plain_vocab = build_vocabularies(
        cfg["plain_file"], cfg["cipher_file"], cfg.get("space_token", "9")
    )
    cfg["cipher_vocab_size"] = len(cipher_vocab)
    cfg["plain_vocab_size"] = len(plain_vocab)

    pairs = load_pairs(cfg["cipher_file"], cfg["plain_file"])
    train_p, val_p, test_p = split_pairs(
        pairs, cfg.get("train_ratio", 0.8), cfg.get("val_ratio", 0.1), cfg.get("seed", 42)
    )

    ml = cfg.get("max_seq_len", 256)
    sp = cfg.get("space_token", "9")
    train_ds = CipherDataset(train_p, cipher_vocab, plain_vocab, ml, sp) # train_p = [("311994523", "hi th"), ("881945", "ok")]
    val_ds = CipherDataset(val_p, cipher_vocab, plain_vocab, ml, sp)
    test_ds = CipherDataset(test_p, cipher_vocab, plain_vocab, ml, sp)

    bs = cfg.get("batch_size", 256)
    nw = cfg.get("num_workers", 4)  # Number of subprocesses to use for data loading
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, collate_fn=collate_fn, num_workers=nw, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, collate_fn=collate_fn, num_workers=nw, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, collate_fn=collate_fn, num_workers=nw, pin_memory=True)

    return train_loader, val_loader, test_loader, cipher_vocab, plain_vocab