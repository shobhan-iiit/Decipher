"""
Task 2 – Model architectures for NWP (SSM) and MLM (BiLSTM).
All recurrent cells are implemented from scratch (no nn.RNN / nn.LSTM).

Optimizations for low perplexity:
- Sequential scan SSM (numerically stable, no complex arithmetic)
- Pre-norm residual blocks with GELU
- Weight tying (embedding ↔ LM head)
- Larger default capacity
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ═══════════════════════════════════════════════
# SSM: State Space Model for Next Word Prediction
# ═══════════════════════════════════════════════

class SSMLayer(nn.Module):
    """
    Diagonal State Space Model layer (S4-inspired).
    Uses sequential scan for numerical stability.

    Discretised SSM:
        x_t = A_bar * x_{t-1} + B_bar * u_t
        y_t = C * x_t + D * u_t
    """

    def __init__(self, input_dim: int, state_dim: int):
        super().__init__()
        self.state_dim = state_dim

        # Learnable SSM parameters (diagonal A for efficiency)
        self.log_A = nn.Parameter(torch.zeros(state_dim))               # log(-A) 
        self.B = nn.Parameter(torch.randn(state_dim, input_dim) * 0.01)
        self.C = nn.Parameter(torch.randn(input_dim, state_dim) * 0.01)
        self.D = nn.Parameter(torch.ones(input_dim))
        self.log_delta = nn.Parameter(torch.zeros(input_dim))           # step size

    def forward(self, u: Tensor) -> Tensor:
        """u: (B, L, D) → (B, L, D)"""
        batch, seq_len, input_dim = u.shape

        # Discretise via ZOH
        delta = F.softplus(self.log_delta)          # (input_dim,) positive
        A = -torch.exp(self.log_A)                  # (state_dim,) negative
        A_bar = torch.exp(delta.mean() * A)         # (state_dim,) stability via mean
        B_bar = self.B * delta.unsqueeze(0)         # (state_dim, input_dim)

        # Sequential scan (numerically stable)
        # x_t = A_bar * x_{t-1} + B_bar * u_t
        # y_t = C * x_t + D * u_t

        x = torch.zeros(batch, self.state_dim, device=u.device)
        outputs = []
        for t in range(seq_len):
            u_t = u[:, t, :]                                             # (B, D)
            Bu = torch.einsum("ni,bi->bn", B_bar, u_t)                   # (B, N)
            x = x * A_bar.unsqueeze(0) + Bu                              # (B, N)
            y = torch.einsum("in,bn->bi", self.C, x) + self.D * u_t     # (B, D)
            outputs.append(y)

        return torch.stack(outputs, dim=1)  # (B, L, D) , output at each time step


class SSMBlock(nn.Module):
    """SSM with pre-norm residual, GELU, and dropout."""

    def __init__(self, hidden_dim: int, state_dim: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.ssm = SSMLayer(hidden_dim, state_dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        x = self.norm(x)  # pre-norm (better gradient flow) 
        x = self.ssm(x)   # SSM layer
        x = self.act(x)   
        x = self.dropout(x) # dropout
        return x + residual # residual connection


class SSMModel(nn.Module):
    """
    Stacked SSM for Next Word Prediction.
    Embedding → projection → SSM blocks → LN → LM head (tied).
    """

    

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 256,
        hidden_dim: int = 512,
        state_dim: int = 64,
        n_layers: int = 4,
        dropout: float = 0.1,
        pad_id: int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)  #[5,10,23] → [[...256...], [...256...], [...256...]]
        self.input_proj = nn.Linear(embedding_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            SSMBlock(hidden_dim, state_dim, dropout) for _ in range(n_layers) # stack SSM blocks
        ])

        self.norm = nn.LayerNorm(hidden_dim) # final layer norm
        self.output_proj = nn.Linear(hidden_dim, embedding_dim) # output projection Converts back to embedding space
        self.lm_head = nn.Linear(embedding_dim, vocab_size, bias=False) # language model head outputs logits for each word in the vocabulary

        # Tie weights
        self.lm_head.weight = self.embedding.weight

        self._init_weights() # initialize weights

    def _init_weights(self):
        nn.init.normal_(self.embedding.weight, std=0.02) # initialize embedding weights
        for m in self.modules():
            if isinstance(m, nn.Linear) and m is not self.lm_head:
                nn.init.xavier_uniform_(m.weight) # initialize linear weights
                if m.bias is not None:
                    nn.init.zeros_(m.bias) # initialize biases to zero

    def forward(self, x: Tensor) -> Tensor:
        """x: (B, L) → (B, L, V) logits"""
        h = self.dropout(self.embedding(x))       # (B, L, E) B = batch size, L = sequence length, E = embedding dimensionS
        h = self.input_proj(h)                    # (B, L, H) H = hidden dimension
        for block in self.blocks:
            h = block(h)
        h = self.norm(h)
        h = self.output_proj(h)                   # (B, L, E) Output projection
        return self.lm_head(h)                    # (B, L, V) V = vocabulary size


# ═══════════════════════════════════════════════
# LSTM Cell (from scratch)
# ═══════════════════════════════════════════════

class LSTMCell(nn.Module):
    """Single LSTM cell with all 4 gates. No nn.LSTM used."""

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.W_ih = nn.Linear(input_dim, 4 * hidden_dim) #input (i), forget (f), candidate (g), output (o)
        self.W_hh = nn.Linear(hidden_dim, 4 * hidden_dim, bias=False)

    def forward(self, x: Tensor, h: Tensor, c: Tensor) -> tuple[Tensor, Tensor]:
        gates = self.W_ih(x) + self.W_hh(h)
        i, f, g, o = gates.chunk(4, dim=-1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f + 1.0)   # forget gate bias trick for better gradients
        o = torch.sigmoid(o)
        g = torch.tanh(g)
        c_t = f * c + i * g
        h_t = o * torch.tanh(c_t) # h_t = hidden state, c_t = cell state
        return h_t, c_t


class BiLSTMLayer(nn.Module):
    """
    Multi-layer Bidirectional LSTM from scratch.
    Concatenates forward + backward outputs: output_dim = 2 * hidden_dim.
    """

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, dropout: float):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = nn.Dropout(dropout)
        self.layer_norms = nn.ModuleList()

        self.fwd_cells = nn.ModuleList()
        self.bwd_cells = nn.ModuleList()

        for i in range(num_layers):
            in_dim = input_dim if i == 0 else 2 * hidden_dim
            self.fwd_cells.append(LSTMCell(in_dim, hidden_dim))
            self.bwd_cells.append(LSTMCell(in_dim, hidden_dim))
            self.layer_norms.append(nn.LayerNorm(2 * hidden_dim)) # Normalize concatenated output

    def forward(self, x: Tensor) -> Tensor:
        """x: (B, L, D) → (B, L, 2H)"""
        batch, seq_len, _ = x.shape
        current = x

        for layer_idx in range(self.num_layers):
            # Forward
            h_f = torch.zeros(batch, self.hidden_dim, device=x.device)
            c_f = torch.zeros(batch, self.hidden_dim, device=x.device)
            fwd_out = []
            for t in range(seq_len):
                h_f, c_f = self.fwd_cells[layer_idx](current[:, t, :], h_f, c_f)
                fwd_out.append(h_f)
            fwd_out = torch.stack(fwd_out, dim=1)

            # Backward
            h_b = torch.zeros(batch, self.hidden_dim, device=x.device)
            c_b = torch.zeros(batch, self.hidden_dim, device=x.device)
            bwd_out = [None] * seq_len
            for t in reversed(range(seq_len)):
                h_b, c_b = self.bwd_cells[layer_idx](current[:, t, :], h_b, c_b)
                bwd_out[t] = h_b
            bwd_out = torch.stack(bwd_out, dim=1)

            # Concat + norm + dropout
            current = torch.cat([fwd_out, bwd_out], dim=-1)
            current = self.layer_norms[layer_idx](current)
            if layer_idx < self.num_layers - 1:
                current = self.dropout(current)

        return current


class BiLSTMModel(nn.Module):
    """
    BiLSTM for Masked Language Modeling.
    Embedding → BiLSTM layers → projection → tied LM head.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 256,
        hidden_dim: int = 512,
        n_layers: int = 2,
        dropout: float = 0.15,
        pad_id: int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.bilstm = BiLSTMLayer(embed_dim, hidden_dim, n_layers, dropout)
        self.norm = nn.LayerNorm(2 * hidden_dim)
        self.output_proj = nn.Linear(2 * hidden_dim, embed_dim)
        self.act = nn.GELU()
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)

        # Tie weights
        self.lm_head.weight = self.embedding.weight

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.embedding.weight, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear) and m is not self.lm_head:
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        """x: (B, L) → (B, L, V) logits"""
        h = self.dropout(self.embedding(x))   # (B, L, E)
        h = self.bilstm(h)                    # (B, L, 2H)
        h = self.norm(h)
        h = self.output_proj(h)               # (B, L, E)
        h = self.act(h)
        return self.lm_head(h)                # (B, L, V)


# ── Model factories ──────────────────────────
def build_bilstm(cfg: dict, vocab_size: int) -> BiLSTMModel:
    mc = cfg["model"]
    return BiLSTMModel(
        vocab_size=vocab_size,
        embed_dim=mc.get("embedding_dim", mc.get("embed_dim", 256)),
        hidden_dim=mc.get("hidden_dim", 512),
        n_layers=mc.get("num_layers", mc.get("n_layers", 2)),
        dropout=mc.get("dropout", 0.15),
    )


def build_ssm(cfg: dict, vocab_size: int) -> SSMModel:
    mc = cfg["model"]
    return SSMModel(
        vocab_size=vocab_size,
        embedding_dim=mc.get("embedding_dim", mc.get("d_model", 256)),
        hidden_dim=mc.get("hidden_dim", 512),
        state_dim=mc.get("state_dim", 64),
        n_layers=mc.get("num_layers", mc.get("n_layers", 4)),
        dropout=mc.get("dropout", 0.1),
    )
