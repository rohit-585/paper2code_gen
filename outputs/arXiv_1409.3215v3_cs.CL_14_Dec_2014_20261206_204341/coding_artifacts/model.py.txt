"""
Deep LSTM Encoder-Decoder architecture for Sequence-to-Sequence Learning.
"""

import torch
import torch.nn as nn
import math
from config import Config

class EncoderLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers):
        super(EncoderLSTM, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

    def forward(self, src_seq):
        # src_seq: [batch_size, src_len] (reversed source sentences)
        embedded = self.embedding(src_seq)
        outputs, (hidden, cell) = self.lstm(embedded)
        # hidden: [num_layers, batch_size, hidden_dim]
        # cell: [num_layers, batch_size, hidden_dim]
        return hidden, cell


class DecoderLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers):
        super(DecoderLSTM, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )
        self.fc_out = nn.Linear(hidden_dim, vocab_size)
        self.vocab_size = vocab_size

    def forward(self, tgt_seq, encoder_hidden, encoder_cell):
        # tgt_seq: [batch_size, tgt_len]
        embedded = self.embedding(tgt_seq)
        outputs, (hidden, cell) = self.lstm(embedded, (encoder_hidden, encoder_cell))
        logits = self.fc_out(outputs)
        return logits, hidden, cell


class Seq2Seq(nn.Module):
    def __init__(self, config: Config):
        super(Seq2Seq, self).__init__()
        self.encoder = EncoderLSTM(
            vocab_size=config.src_vocab_size,
            embed_dim=config.embed_dim,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers
        )
        self.decoder = DecoderLSTM(
            vocab_size=config.tgt_vocab_size,
            embed_dim=config.embed_dim,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers
        )
        self.init_weights(config.init_weight_bound)

    def init_weights(self, bound):
        """Initialize all parameters with uniform distribution between -bound and bound (Paper Section 3.4)."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.uniform_(p, -bound, bound)
            else:
                nn.init.uniform_(p, -bound, bound)

    def forward(self, src_seq, tgt_in):
        # src_seq: [batch_size, src_len] (reversed)
        # tgt_in: [batch_size, tgt_len] (teacher forcing input, starting with <BOS>)
        h, c = self.encoder(src_seq)
        logits, _, _ = self.decoder(tgt_in, h, c)
        return logits
