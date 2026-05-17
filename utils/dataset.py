"""
dataset.py
----------
Loads Dakshina TSV files, builds character vocabularies,
and returns PyTorch Dataset objects ready for DataLoader.

TSV format: hindi_devanagari <TAB> latin_romanized <TAB> frequency
Our task  : latin (input)  -->  devanagari (target)
"""

import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from collections import Counter

# ── Special token constants ──────────────────────────────────────────────────
PAD_TOKEN = "<PAD>"   # index 0  – padding (ignored in loss)
SOS_TOKEN = "<SOS>"   # index 1  – start-of-sequence (decoder seed)
EOS_TOKEN = "<EOS>"   # index 2  – end-of-sequence   (stop signal)
UNK_TOKEN = "<UNK>"   # index 3  – rare / unseen character
SPECIAL_TOKENS = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN]

PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2
UNK_IDX = 3


class Vocabulary:
    """Maps characters <-> integer indices."""

    def __init__(self):
        self.char2idx = {t: i for i, t in enumerate(SPECIAL_TOKENS)}
        self.idx2char = {i: t for i, t in enumerate(SPECIAL_TOKENS)}

    def build(self, char_counter: Counter, min_freq: int = 1):
        for char, freq in char_counter.items():
            if freq >= min_freq and char not in self.char2idx:
                idx = len(self.char2idx)
                self.char2idx[char] = idx
                self.idx2char[idx] = char

    def encode(self, text: str) -> list[int]:
        return [self.char2idx.get(c, UNK_IDX) for c in text]

    def decode(self, indices: list[int]) -> str:
        chars = []
        for idx in indices:
            token = self.idx2char.get(idx, UNK_TOKEN)
            if token in (SOS_TOKEN, PAD_TOKEN):
                continue
            if token == EOS_TOKEN:
                break
            chars.append(token)
        return "".join(chars)

    def __len__(self):
        return len(self.char2idx)


def load_tsv(filepath: str) -> list[tuple[str, str]]:
    """
    Returns list of (latin_input, devanagari_target) pairs.
    Skips rows that don't have at least 2 tab-separated columns.
    """
    pairs = []
    with open(filepath, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            hindi_native = parts[0].strip()
            latin_roman  = parts[1].strip()
            if hindi_native and latin_roman:
                pairs.append((latin_roman, hindi_native))
    return pairs


def build_vocabularies(train_pairs: list[tuple[str, str]]):
    """Build source (latin) and target (devanagari) vocabularies from training data."""
    src_counter = Counter()
    tgt_counter = Counter()
    for src, tgt in train_pairs:
        src_counter.update(src)
        tgt_counter.update(tgt)

    src_vocab = Vocabulary()
    src_vocab.build(src_counter)

    tgt_vocab = Vocabulary()
    tgt_vocab.build(tgt_counter)

    return src_vocab, tgt_vocab


class TransliterationDataset(Dataset):
    """
    Each item: (src_tensor, tgt_tensor)
    src_tensor: [len]            – encoded latin chars (no SOS/EOS)
    tgt_tensor: [len+2]          – <SOS> + encoded devanagari + <EOS>
    """

    def __init__(self, pairs: list[tuple[str, str]],
                 src_vocab: Vocabulary, tgt_vocab: Vocabulary):
        self.pairs     = pairs
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src_str, tgt_str = self.pairs[idx]
        src_ids = self.src_vocab.encode(src_str)
        tgt_ids = [SOS_IDX] + self.tgt_vocab.encode(tgt_str) + [EOS_IDX]
        return (torch.tensor(src_ids, dtype=torch.long),
                torch.tensor(tgt_ids, dtype=torch.long))


def collate_fn(batch):
    """
    Pads a batch of variable-length sequences.
    Returns:
        src_padded : (batch, src_max_len)
        tgt_padded : (batch, tgt_max_len)
        src_lengths: (batch,)  – original lengths before padding
    """
    src_seqs, tgt_seqs = zip(*batch)
    src_lengths = torch.tensor([s.size(0) for s in src_seqs], dtype=torch.long)
    src_padded  = pad_sequence(src_seqs, batch_first=True, padding_value=PAD_IDX)
    tgt_padded  = pad_sequence(tgt_seqs, batch_first=True, padding_value=PAD_IDX)
    return src_padded, tgt_padded, src_lengths
