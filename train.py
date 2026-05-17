"""
train.py
--------
Main training script.

Run:
    python train.py

Outputs saved to:
    checkpoints/best_model.pt  – best model on validation loss
    checkpoints/vocab.pt       – src_vocab and tgt_vocab (needed at inference)
"""

import os
import time
import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# ── Project imports ───────────────────────────────────────────────────────────
from utils.dataset import (
    load_tsv, build_vocabularies,
    TransliterationDataset, collate_fn
)
from models.model import Encoder, Decoder, Seq2Seq

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION  (change paths if your dataset is elsewhere)
# ─────────────────────────────────────────────────────────────────────────────
DATA_DIR   = "dakshina_dataset_v1.0/hi/lexicons"
TRAIN_FILE = os.path.join(DATA_DIR, "hi.translit.sampled.train.tsv")
DEV_FILE   = os.path.join(DATA_DIR, "hi.translit.sampled.dev.tsv")
TEST_FILE  = os.path.join(DATA_DIR, "hi.translit.sampled.test.tsv")

CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ── Hyperparameters ───────────────────────────────────────────────────────────
EMBED_DIM             = 256
HIDDEN_DIM            = 512
DROPOUT               = 0.3
BATCH_SIZE            = 64
LEARNING_RATE         = 0.001
NUM_EPOCHS            = 25
TEACHER_FORCING_RATIO = 0.5
CLIP_GRAD_NORM        = 1.0          # gradient clipping to stabilise training

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def exact_match_accuracy(model, loader, tgt_vocab, device):
    """Word-level exact match: predicted Devanagari == ground truth."""
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for src, tgt, src_lengths in loader:
            src, tgt, src_lengths = src.to(device), tgt.to(device), src_lengths.to(device)
            preds = model.translate(src, src_lengths)
            for i, pred_ids in enumerate(preds):
                pred_str = tgt_vocab.decode(pred_ids)
                # tgt[i] has SOS at 0; strip SOS and EOS for gold
                gold_ids = tgt[i, 1:].tolist()          # skip <SOS>
                gold_str = tgt_vocab.decode(gold_ids)
                if pred_str == gold_str:
                    correct += 1
                total += 1
    return correct / total if total > 0 else 0.0


def train_epoch(model, loader, optimizer, criterion, device, tf_ratio):
    model.train()
    epoch_loss = 0
    for src, tgt, src_lengths in loader:
        src, tgt, src_lengths = src.to(device), tgt.to(device), src_lengths.to(device)

        optimizer.zero_grad()
        # outputs: (B, tgt_len-1, vocab_size)
        outputs = model(src, src_lengths, tgt, teacher_forcing_ratio=tf_ratio)

        # Reshape for CrossEntropyLoss: (B * (tgt_len-1), vocab_size) vs (B * (tgt_len-1),)
        V        = outputs.size(2)
        outputs_ = outputs.reshape(-1, V)
        targets_ = tgt[:, 1:].reshape(-1)              # shift: skip <SOS>, keep <EOS>

        loss = criterion(outputs_, targets_)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD_NORM)
        optimizer.step()
        epoch_loss += loss.item()

    return epoch_loss / len(loader)


def evaluate_epoch(model, loader, criterion, device):
    model.eval()
    epoch_loss = 0
    with torch.no_grad():
        for src, tgt, src_lengths in loader:
            src, tgt, src_lengths = src.to(device), tgt.to(device), src_lengths.to(device)
            outputs = model(src, src_lengths, tgt, teacher_forcing_ratio=0.0)
            V        = outputs.size(2)
            outputs_ = outputs.reshape(-1, V)
            targets_ = tgt[:, 1:].reshape(-1)
            loss = criterion(outputs_, targets_)
            epoch_loss += loss.item()
    return epoch_loss / len(loader)


def epoch_time(start, end):
    elapsed = end - start
    return int(elapsed // 60), int(elapsed % 60)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ── 1. Load data ──────────────────────────────────────────────────────────
    print("Loading dataset...")
    train_pairs = load_tsv(TRAIN_FILE)
    dev_pairs   = load_tsv(DEV_FILE)
    test_pairs  = load_tsv(TEST_FILE)
    print(f"  Train: {len(train_pairs):,}  Dev: {len(dev_pairs):,}  Test: {len(test_pairs):,}")

    # ── 2. Build vocabularies ─────────────────────────────────────────────────
    src_vocab, tgt_vocab = build_vocabularies(train_pairs)
    print(f"  Source vocab size: {len(src_vocab)}  |  Target vocab size: {len(tgt_vocab)}")

    # Save vocabularies alongside checkpoints
    torch.save({"src_vocab": src_vocab, "tgt_vocab": tgt_vocab},
               os.path.join(CHECKPOINT_DIR, "vocab.pt"))

    # ── 3. Datasets & DataLoaders ─────────────────────────────────────────────
    train_dataset = TransliterationDataset(train_pairs, src_vocab, tgt_vocab)
    dev_dataset   = TransliterationDataset(dev_pairs,   src_vocab, tgt_vocab)
    test_dataset  = TransliterationDataset(test_pairs,  src_vocab, tgt_vocab)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                              shuffle=True,  collate_fn=collate_fn, num_workers=2)
    dev_loader   = DataLoader(dev_dataset,   batch_size=BATCH_SIZE,
                              shuffle=False, collate_fn=collate_fn, num_workers=2)
    test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE,
                              shuffle=False, collate_fn=collate_fn, num_workers=2)

    # ── 4. Build model ────────────────────────────────────────────────────────
    enc_output_dim = HIDDEN_DIM * 2          # bidirectional GRU output size

    encoder = Encoder(
        src_vocab_size = len(src_vocab),
        embed_dim      = EMBED_DIM,
        hidden_dim     = HIDDEN_DIM,
        dropout        = DROPOUT
    )
    decoder = Decoder(
        tgt_vocab_size = len(tgt_vocab),
        embed_dim      = EMBED_DIM,
        hidden_dim     = HIDDEN_DIM,
        enc_output_dim = enc_output_dim,
        dropout        = DROPOUT
    )
    model = Seq2Seq(encoder, decoder, device).to(device)

    # Parameter count
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel built.  Trainable parameters: {total_params:,}")
    print(model)

    # ── 5. Optimiser & Loss ───────────────────────────────────────────────────
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # ignore_index=0 → PAD tokens do not contribute to loss
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    # ── 6. Training loop ──────────────────────────────────────────────────────
    best_val_loss = float("inf")
    print(f"\n{'Epoch':>5} | {'Train Loss':>10} | {'Train PPL':>10} | "
          f"{'Val Loss':>8} | {'Val PPL':>8} | {'Time':>6}")
    print("-" * 65)

    for epoch in range(1, NUM_EPOCHS + 1):
        start = time.time()

        train_loss = train_epoch(model, train_loader, optimizer, criterion,
                                 device, TEACHER_FORCING_RATIO)
        val_loss   = evaluate_epoch(model, dev_loader, criterion, device)

        end = time.time()
        mins, secs = epoch_time(start, end)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(),
                       os.path.join(CHECKPOINT_DIR, "best_model.pt"))
            marker = " ✓"
        else:
            marker = ""

        print(f"{epoch:>5} | {train_loss:>10.4f} | {math.exp(train_loss):>10.3f} | "
              f"{val_loss:>8.4f} | {math.exp(val_loss):>8.3f} | "
              f"{mins}m {secs}s{marker}")

    # ── 7. Final evaluation on test set ───────────────────────────────────────
    print("\nLoading best model for test evaluation...")
    model.load_state_dict(
        torch.load(os.path.join(CHECKPOINT_DIR, "best_model.pt"),
                   map_location=device)
    )
    test_loss = evaluate_epoch(model, test_loader, criterion, device)
    test_acc  = exact_match_accuracy(model, test_loader, tgt_vocab, device)

    print(f"\nTest Loss : {test_loss:.4f}  |  Test PPL : {math.exp(test_loss):.3f}")
    print(f"Test Exact-Match Accuracy : {test_acc * 100:.2f}%")

    # ── 8. Quick demo on a few test samples ───────────────────────────────────
    print("\n── Sample Predictions ──────────────────────────────────────")
    print(f"{'Input (Latin)':>20} | {'Predicted':>20} | {'Gold':>20}")
    print("-" * 66)
    demo_pairs = test_pairs[:10]
    model.eval()
    for src_str, tgt_str in demo_pairs:
        src_ids = torch.tensor([src_vocab.encode(src_str)], dtype=torch.long).to(device)
        src_len = torch.tensor([src_ids.size(1)], dtype=torch.long).to(device)
        pred_ids = model.translate(src_ids, src_len)[0]
        pred_str = tgt_vocab.decode(pred_ids)
        print(f"{src_str:>20} | {pred_str:>20} | {tgt_str:>20}")


if __name__ == "__main__":
    main()
