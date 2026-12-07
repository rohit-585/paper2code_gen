import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import TransformerConfig


class PositionalEncoding(nn.Module):
    """
    Sinusoidal Positional Encoding as defined in Section 3.5:
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # Shape: [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch_size, seq_len, d_model]
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


class ScaledDotProductAttention(nn.Module):
    """
    Scaled Dot-Product Attention (Section 3.2.1):
    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
    """

    def __init__(self, d_k: int, dropout: float = 0.1):
        super().__init__()
        self.d_k = d_k
        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # q: [batch_size, num_heads, len_q, d_k]
        # k: [batch_size, num_heads, len_k, d_k]
        # v: [batch_size, num_heads, len_v, d_v] (len_k == len_v)
        # mask: broadcastable to [batch_size, num_heads, len_q, len_k]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            # Masked positions (where mask == 0 or False) set to -1e9
            scores = scores.masked_fill(mask == 0, -1e9)

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        output = torch.matmul(attn_weights, v)
        return output, attn_weights


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention (Section 3.2.2):
    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Linear projections W_q, W_k, W_v
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)

        # Output projection W_o
        self.w_o = nn.Linear(d_model, d_model)

        self.attention = ScaledDotProductAttention(self.d_k, dropout=dropout)
        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = query.size(0)

        # 1) Linearly project and split into h heads: [batch_size, num_heads, seq_len, d_k]
        q = self.w_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        k = self.w_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        v = self.w_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        # 2) Scaled dot-product attention
        out, attn_weights = self.attention(q, k, v, mask=mask)

        # 3) Concatenate heads and project
        out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        output = self.w_o(out)
        return output, attn_weights


class PositionwiseFeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network (Section 3.3):
    FFN(x) = max(0, x W_1 + b_1) W_2 + b_2
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_2(self.dropout(F.relu(self.w_1(x))))


class EncoderLayer(nn.Module):
    """
    Single Encoder layer (Section 3.1):
    Two sub-layers: Multi-Head Self-Attention and Position-wise Feed-Forward.
    Residual connections followed by LayerNorm: LayerNorm(x + Sublayer(x))
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model, eps=1e-6)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-6)
        self.dropout1 = nn.Dropout(p=dropout)
        self.dropout2 = nn.Dropout(p=dropout)

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Sub-layer 1: Self-attention with residual and layernorm
        attn_out, _ = self.self_attn(x, x, x, mask=mask)
        x = self.norm1(x + self.dropout1(attn_out))

        # Sub-layer 2: Feed-forward with residual and layernorm
        ff_out = self.feed_forward(x)
        x = self.norm2(x + self.dropout2(ff_out))
        return x


class Encoder(nn.Module):
    """
    Encoder composed of a stack of N identical layers (Section 3.1).
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.layers = nn.ModuleList([
            EncoderLayer(
                d_model=config.d_model,
                num_heads=config.num_heads,
                d_ff=config.d_ff,
                dropout=config.dropout,
            )
            for _ in range(config.num_layers)
        ])

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, mask=mask)
        return x


class DecoderLayer(nn.Module):
    """
    Single Decoder layer (Section 3.1):
    Three sub-layers: Masked Self-Attention, Encoder-Decoder Attention, and FFN.
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout=dropout)

        self.norm1 = nn.LayerNorm(d_model, eps=1e-6)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-6)
        self.norm3 = nn.LayerNorm(d_model, eps=1e-6)

        self.dropout1 = nn.Dropout(p=dropout)
        self.dropout2 = nn.Dropout(p=dropout)
        self.dropout3 = nn.Dropout(p=dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Sub-layer 1: Masked self-attention
        attn_out, _ = self.self_attn(x, x, x, mask=tgt_mask)
        x = self.norm1(x + self.dropout1(attn_out))

        # Sub-layer 2: Encoder-decoder cross-attention
        cross_out, _ = self.cross_attn(query=x, key=memory, value=memory, mask=src_mask)
        x = self.norm2(x + self.dropout2(cross_out))

        # Sub-layer 3: Feed-forward
        ff_out = self.feed_forward(x)
        x = self.norm3(x + self.dropout3(ff_out))
        return x


class Decoder(nn.Module):
    """
    Decoder composed of a stack of N identical layers (Section 3.1).
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.layers = nn.ModuleList([
            DecoderLayer(
                d_model=config.d_model,
                num_heads=config.num_heads,
                d_ff=config.d_ff,
                dropout=config.dropout,
            )
            for _ in range(config.num_layers)
        ])

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, memory, src_mask=src_mask, tgt_mask=tgt_mask)
        return x


class Transformer(nn.Module):
    """
    The complete Transformer model (Section 3 & Figure 1).
    Includes:
    - Input and output embeddings multiplied by sqrt(d_model) (Section 3.4)
    - Sinusoidal positional encodings (Section 3.5)
    - Shared weight matrix between embeddings and pre-softmax linear (Section 3.4)
    - Encoder and Decoder stacks
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        self.d_model = config.d_model

        # Embeddings
        self.src_embed = nn.Embedding(config.src_vocab_size, config.d_model, padding_idx=config.pad_idx)
        self.tgt_embed = nn.Embedding(config.tgt_vocab_size, config.d_model, padding_idx=config.pad_idx)

        # Positional Encoding
        self.pos_encoder = PositionalEncoding(config.d_model, dropout=config.dropout, max_len=config.max_len)

        # Encoder and Decoder
        self.encoder = Encoder(config)
        self.decoder = Decoder(config)

        # Final linear projection before softmax
        self.generator = nn.Linear(config.d_model, config.tgt_vocab_size, bias=False)

        # Weight tying (Section 3.4): share weights between embeddings and pre-softmax projection
        if config.share_embeddings:
            if config.src_vocab_size == config.tgt_vocab_size:
                self.src_embed.weight = self.tgt_embed.weight
            self.generator.weight = self.tgt_embed.weight

        self._init_parameters()

    def _init_parameters(self):
        """Initialize parameters with Xavier uniform (Glorot)."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    @staticmethod
    def create_padding_mask(seq: torch.Tensor, pad_idx: int) -> torch.Tensor:
        """
        Creates a mask for padded tokens: [batch_size, 1, 1, seq_len]
        1 for non-pad tokens, 0 for pad tokens.
        """
        return (seq != pad_idx).unsqueeze(1).unsqueeze(2)

    @staticmethod
    def create_subsequent_mask(size: int) -> torch.Tensor:
        """
        Creates a lower triangular mask to prevent attending to future tokens:
        [1, 1, size, size]
        """
        subsequent_mask = torch.tril(torch.ones(size, size, dtype=torch.uint8))
        return subsequent_mask.unsqueeze(0).unsqueeze(1) != 0

    def make_src_mask(self, src: torch.Tensor) -> torch.Tensor:
        # src: [batch_size, src_len]
        return self.create_padding_mask(src, self.config.pad_idx)

    def make_tgt_mask(self, tgt: torch.Tensor) -> torch.Tensor:
        # tgt: [batch_size, tgt_len]
        padding_mask = self.create_padding_mask(tgt, self.config.pad_idx)
        subsequent_mask = self.create_subsequent_mask(tgt.size(1)).to(tgt.device)
        return padding_mask & subsequent_mask

    def encode(self, src: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        # Embeddings scaled by sqrt(d_model) (Section 3.4)
        src_repr = self.src_embed(src) * math.sqrt(self.d_model)
        src_repr = self.pos_encoder(src_repr)
        return self.encoder(src_repr, mask=src_mask)

    def decode(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        src_mask: torch.Tensor,
        tgt_mask: torch.Tensor,
    ) -> torch.Tensor:
        # Embeddings scaled by sqrt(d_model) (Section 3.4)
        tgt_repr = self.tgt_embed(tgt) * math.sqrt(self.d_model)
        tgt_repr = self.pos_encoder(tgt_repr)
        return self.decoder(tgt_repr, memory, src_mask=src_mask, tgt_mask=tgt_mask)

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass through encoder-decoder.
        src: [batch_size, src_len]
        tgt: [batch_size, tgt_len]
        """
        if src_mask is None:
            src_mask = self.make_src_mask(src)
        if tgt_mask is None:
            tgt_mask = self.make_tgt_mask(tgt)

        memory = self.encode(src, src_mask)
        decoder_output = self.decode(tgt, memory, src_mask, tgt_mask)
        logits = self.generator(decoder_output)
        return logits
