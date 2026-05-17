"""
inference.py
------------
Load a trained checkpoint and transliterate interactively.

Usage:
    python inference.py
    python inference.py --input "namaste"
    python inference.py --file my_words.txt
"""

import argparse
import torch
from models.model import Encoder, Decoder, Seq2Seq

CHECKPOINT_DIR = "checkpoints"
EMBED_DIM  = 256
HIDDEN_DIM = 512


def load_model(device):
    # Load vocabularies
    vocab_data = torch.load(
        f"{CHECKPOINT_DIR}/vocab.pt", map_location=device
    )
    src_vocab = vocab_data["src_vocab"]
    tgt_vocab = vocab_data["tgt_vocab"]

    enc_output_dim = HIDDEN_DIM * 2

    encoder = Encoder(len(src_vocab), EMBED_DIM, HIDDEN_DIM)
    decoder = Decoder(len(tgt_vocab), EMBED_DIM, HIDDEN_DIM, enc_output_dim)
    model   = Seq2Seq(encoder, decoder, device).to(device)

    model.load_state_dict(
        torch.load(f"{CHECKPOINT_DIR}/best_model.pt", map_location=device)
    )
    model.eval()
    return model, src_vocab, tgt_vocab


def transliterate(word: str, model, src_vocab, tgt_vocab, device) -> str:
    src_ids = torch.tensor([src_vocab.encode(word)], dtype=torch.long).to(device)
    src_len = torch.tensor([src_ids.size(1)], dtype=torch.long)
    pred_ids = model.translate(src_ids, src_len)[0]
    return tgt_vocab.decode(pred_ids)


def main():
    parser = argparse.ArgumentParser(description="English → Hindi transliteration")
    parser.add_argument("--input", type=str, default=None,
                        help="Single word to transliterate")
    parser.add_argument("--file",  type=str, default=None,
                        help="Path to a text file with one word per line")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model, src_vocab, tgt_vocab = load_model(device)
    print("Model loaded.\n")

    if args.input:
        result = transliterate(args.input, model, src_vocab, tgt_vocab, device)
        print(f"{args.input}  →  {result}")

    elif args.file:
        with open(args.file) as f:
            words = [line.strip() for line in f if line.strip()]
        for word in words:
            result = transliterate(word, model, src_vocab, tgt_vocab, device)
            print(f"{word:>25}  →  {result}")

    else:
        # Interactive REPL
        print("Interactive mode. Type a romanized word and press Enter.")
        print("(Type 'quit' to exit)\n")
        while True:
            word = input("Input: ").strip()
            if word.lower() in ("quit", "exit", "q"):
                break
            if word:
                result = transliterate(word, model, src_vocab, tgt_vocab, device)
                print(f"  →  {result}\n")


if __name__ == "__main__":
    main()
