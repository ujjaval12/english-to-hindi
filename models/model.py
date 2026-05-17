"""
model.py
--------
Sequence-to-Sequence transliteration model built ENTIRELY from scratch.

Architecture:
  Encoder  : Embedding → Bidirectional GRU → Linear projection
  Attention: Bahdanau (additive) attention mechanism
  Decoder  : Embedding → Unidirectional GRU + Attention → Linear classifier
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import random


# ─────────────────────────────────────────────────────────────────────────────
# 1. ENCODER
# ─────────────────────────────────────────────────────────────────────────────
class Encoder(nn.Module):
    """
    Reads the full latin (romanized) character sequence and produces:
      - encoder_outputs : (batch, src_len, hidden_dim)   – all hidden states
      - hidden          : (batch, hidden_dim)             – final hidden state
                          (projected from bidirectional to single direction)
    """

    def __init__(self, src_vocab_size: int, embed_dim: int,
                 hidden_dim: int, dropout: float = 0.3):
        super().__init__()

        # Character embedding
        self.embedding = nn.Embedding(src_vocab_size, embed_dim, padding_idx=0)

        # Bidirectional GRU – captures both left→right and right→left context.
        # Output size per timestep = hidden_dim * 2 (concat of both directions).
        self.gru = nn.GRU(
            input_size  = embed_dim,
            hidden_size = hidden_dim,
            batch_first = True,
            bidirectional = True
        )

        # Project concatenated bidirectional hidden → single hidden_dim vector
        # so the Decoder (which is unidirectional) can be initialised from it.
        self.fc_hidden = nn.Linear(hidden_dim * 2, hidden_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(self, src, src_lengths):
        """
        src         : (batch, src_len)
        src_lengths : (batch,)   – real lengths before padding
        Returns
          enc_outputs : (batch, src_len, hidden_dim * 2)
          hidden      : (batch, hidden_dim)
        """
        embedded = self.dropout(self.embedding(src))   # (B, L, E)

        # Pack → GRU → Unpack  (ignores padding during computation)
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, src_lengths.cpu(),
            batch_first=True, enforce_sorted=False
        )
        packed_outputs, hidden = self.gru(packed)
        enc_outputs, _ = nn.utils.rnn.pad_packed_sequence(
            packed_outputs, batch_first=True
        )
        # enc_outputs : (B, L, H*2)
        # hidden      : (2, B, H)  – 2 directions stacked

        # Merge the two direction final states → tanh projection
        # hidden[-2] = forward final state, hidden[-1] = backward final state
        hidden = torch.tanh(
            self.fc_hidden(torch.cat((hidden[-2], hidden[-1]), dim=1))
        )                                               # (B, H)

        return enc_outputs, hidden


# ─────────────────────────────────────────────────────────────────────────────
# 2. BAHDANAU (ADDITIVE) ATTENTION
# ─────────────────────────────────────────────────────────────────────────────
class BahdanauAttention(nn.Module):
    """
    At each decoder step computes a weighted context vector over encoder outputs.

    Score(s, h_i) = v · tanh( W1·s + W2·h_i )
      s   : current decoder hidden state  (B, H)
      h_i : encoder output at position i  (B, L, H*2)

    Returns
      context     : (B, H*2)   – weighted sum of encoder outputs
      attn_weights: (B, L)     – soft alignment weights (sum to 1)
    """

    def __init__(self, dec_hidden_dim: int, enc_output_dim: int):
        super().__init__()
        self.W1 = nn.Linear(dec_hidden_dim, dec_hidden_dim, bias=False)
        self.W2 = nn.Linear(enc_output_dim, dec_hidden_dim, bias=False)
        self.v  = nn.Linear(dec_hidden_dim, 1, bias=False)

    def forward(self, decoder_hidden, encoder_outputs, src_mask=None):
        """
        decoder_hidden  : (B, H)
        encoder_outputs : (B, L, H*2)
        src_mask        : (B, L)  – True where padding (to mask out scores)
        """
        # Expand decoder hidden to match sequence length
        s = decoder_hidden.unsqueeze(1)                 # (B, 1, H)

        # Compute energy scores
        energy = torch.tanh(
            self.W1(s) + self.W2(encoder_outputs)       # (B, L, H)
        )
        scores = self.v(energy).squeeze(2)              # (B, L)

        # Mask padding positions with -inf before softmax
        if src_mask is not None:
            scores = scores.masked_fill(src_mask, float("-inf"))

        attn_weights = F.softmax(scores, dim=1)         # (B, L)

        # Weighted sum of encoder outputs
        context = torch.bmm(
            attn_weights.unsqueeze(1), encoder_outputs  # (B, 1, L) x (B, L, H*2)
        ).squeeze(1)                                    # (B, H*2)

        return context, attn_weights


# ─────────────────────────────────────────────────────────────────────────────
# 3. DECODER
# ─────────────────────────────────────────────────────────────────────────────
class Decoder(nn.Module):
    """
    Generates the Devanagari output one character at a time.
    At each step:
      1. Embed the previous target character.
      2. Query Attention → context vector.
      3. Feed [embedding || context] into GRU.
      4. Classify over Devanagari vocabulary.
    """

    def __init__(self, tgt_vocab_size: int, embed_dim: int,
                 hidden_dim: int, enc_output_dim: int, dropout: float = 0.3):
        super().__init__()

        self.embedding = nn.Embedding(tgt_vocab_size, embed_dim, padding_idx=0)

        self.attention = BahdanauAttention(hidden_dim, enc_output_dim)

        # GRU input = target embedding  +  context vector
        self.gru = nn.GRU(
            input_size  = embed_dim + enc_output_dim,
            hidden_size = hidden_dim,
            batch_first = True
        )

        # Classifier: maps hidden state → vocabulary logits
        self.fc_out = nn.Linear(hidden_dim, tgt_vocab_size)

        self.dropout = nn.Dropout(dropout)

    def forward(self, tgt_token, hidden, encoder_outputs, src_mask=None):
        """
        tgt_token       : (B,)         – previous output token (or <SOS>)
        hidden          : (B, H)       – current decoder hidden state
        encoder_outputs : (B, L, H*2)

        Returns
          logits      : (B, vocab_size)
          hidden      : (B, H)         – updated hidden state
          attn_weights: (B, L)
        """
        tgt_token = tgt_token.unsqueeze(1)              # (B, 1)
        embedded  = self.dropout(self.embedding(tgt_token))  # (B, 1, E)

        # Attention
        context, attn_weights = self.attention(
            hidden, encoder_outputs, src_mask
        )                                               # context: (B, H*2)

        # Concatenate embedding + context, feed to GRU
        gru_input = torch.cat(
            [embedded, context.unsqueeze(1)], dim=2    # (B, 1, E + H*2)
        )
        hidden_3d = hidden.unsqueeze(0)                 # (1, B, H)
        output, hidden_3d = self.gru(gru_input, hidden_3d)
        hidden = hidden_3d.squeeze(0)                   # (B, H)

        logits = self.fc_out(output.squeeze(1))         # (B, vocab_size)

        return logits, hidden, attn_weights


# ─────────────────────────────────────────────────────────────────────────────
# 4. SEQ2SEQ (FULL MODEL)
# ─────────────────────────────────────────────────────────────────────────────
class Seq2Seq(nn.Module):
    """
    Wraps Encoder + Decoder and runs the full training / inference loop.

    Teacher Forcing:
      During training, with probability `teacher_forcing_ratio` the model
      feeds the ACTUAL target character to the decoder (teacher forcing).
      Otherwise it feeds its OWN prediction. This stabilises early training.
    """

    def __init__(self, encoder: Encoder, decoder: Decoder, device: torch.device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device  = device

    def _make_src_mask(self, src: torch.Tensor) -> torch.Tensor:
        """Returns True where src == PAD (to mask attention)."""
        return src == 0                                 # (B, L)

    def forward(self, src, src_lengths, tgt,
                teacher_forcing_ratio: float = 0.5):
        """
        src         : (B, src_len)
        src_lengths : (B,)
        tgt         : (B, tgt_len)  – includes <SOS> at position 0 and <EOS> at end
        teacher_forcing_ratio: float in [0, 1]

        Returns
          outputs : (B, tgt_len-1, tgt_vocab_size)  – logits for each output step
        """
        batch_size   = src.size(0)
        tgt_len      = tgt.size(1)
        tgt_vocab_sz = self.decoder.fc_out.out_features

        enc_outputs, hidden = self.encoder(src, src_lengths)
        src_mask = self._make_src_mask(src)

        # Storage tensor for all step outputs
        outputs = torch.zeros(batch_size, tgt_len - 1, tgt_vocab_sz,
                              device=self.device)

        # First decoder input = <SOS> token
        dec_input = tgt[:, 0]                           # (B,)

        for t in range(1, tgt_len):
            logits, hidden, _ = self.decoder(
                dec_input, hidden, enc_outputs, src_mask
            )
            outputs[:, t - 1, :] = logits

            # Teacher forcing decision
            use_teacher = random.random() < teacher_forcing_ratio
            dec_input = tgt[:, t] if use_teacher else logits.argmax(dim=1)

        return outputs                                  # (B, tgt_len-1, V)

    @torch.no_grad()
    def translate(self, src: torch.Tensor, src_lengths: torch.Tensor,
                  max_len: int = 50, sos_idx: int = 1, eos_idx: int = 2):
        """
        Greedy decoding (inference only – no teacher forcing).

        Returns
          predictions : list of lists of token indices (one per sample)
        """
        self.eval()
        enc_outputs, hidden = self.encoder(src, src_lengths)
        src_mask = self._make_src_mask(src)

        batch_size   = src.size(0)
        dec_input    = torch.full((batch_size,), sos_idx,
                                  dtype=torch.long, device=self.device)
        predictions  = [[] for _ in range(batch_size)]
        finished     = [False] * batch_size

        for _ in range(max_len):
            logits, hidden, _ = self.decoder(
                dec_input, hidden, enc_outputs, src_mask
            )
            next_tokens = logits.argmax(dim=1)          # (B,)

            for i in range(batch_size):
                if not finished[i]:
                    tok = next_tokens[i].item()
                    if tok == eos_idx:
                        finished[i] = True
                    else:
                        predictions[i].append(tok)

            dec_input = next_tokens
            if all(finished):
                break

        return predictions
