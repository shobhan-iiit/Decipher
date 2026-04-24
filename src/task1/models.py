"""RNN and LSTM models for cipher decryption (token-level classification).

Architecture:  Embedding -> Custom RNN/LSTM -> Linear -> Logits(B, T, V)
All recurrent cells implemented from scratch — no nn.RNN / nn.LSTM.
"""

import torch
import torch.nn as nn


class RNNCellManual(nn.Module):
    """h_t = tanh(W_ih * x_t + b_ih + W_hh * h_{t-1} + b_hh)"""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.W_ih = nn.Linear(input_size, hidden_size, bias=True)
        self.W_hh = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(self, x, h):
        return torch.tanh(self.W_ih(x) + self.W_hh(h))


class LSTMCellManual(nn.Module):
    """LSTM cell with all four gates computed from scratch."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.W_ih = nn.Linear(input_size, 4 * hidden_size, bias=True)
        self.W_hh = nn.Linear(hidden_size, 4 * hidden_size, bias=True)

    def forward(self, x, h, c):
        gates = self.W_ih(x) + self.W_hh(h)
        H = self.hidden_size
        i = torch.sigmoid(gates[:, 0 * H : 1 * H])   # input gate
        f = torch.sigmoid(gates[:, 1 * H : 2 * H])   # forget gate
        g = torch.tanh(gates[:, 2 * H : 3 * H])       # cell gate
        o = torch.sigmoid(gates[:, 3 * H : 4 * H])   # output gate
        c_new = f * c + i * g
        h_new = o * torch.tanh(c_new)
        return h_new, c_new


class CustomRNN(nn.Module):
    """Multi-layer unidirectional RNN from scratch."""

    def __init__(self, input_size, hidden_size, num_layers=1, dropout=0.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.cells = nn.ModuleList([
            RNNCellManual(input_size if i == 0 else hidden_size, hidden_size)
            for i in range(num_layers)
        ])
        self.drop = nn.Dropout(dropout) if num_layers > 1 and dropout > 0 else None

    def forward(self, x, lengths):
        B, T, _ = x.shape # B = batch size, T = sequence length, _ = embedding dimension
        device = x.device # Ensure that the hidden states are on the same device as the input
        h = [torch.zeros(B, self.hidden_size, device=device) for _ in range(self.num_layers)]
        outputs = []

        for t in range(T):
            x_t = x[:, t, :]
            active = (t < lengths).unsqueeze(1).to(device)
            inp = x_t
            for layer, cell in enumerate(self.cells):
                h_new = cell(inp, h[layer]) # h_new = hidden state of the current layer
                h[layer] = torch.where(active, h_new, h[layer])
                inp = self.drop(h[layer]) if self.drop and layer < self.num_layers - 1 else h[layer]
            outputs.append(h[-1].unsqueeze(1))

        return torch.cat(outputs, dim=1)


class CustomLSTM(nn.Module):
    """Multi-layer unidirectional LSTM from scratch."""

    def __init__(self, input_size, hidden_size, num_layers=1, dropout=0.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.cells = nn.ModuleList([
            LSTMCellManual(input_size if i == 0 else hidden_size, hidden_size)
            for i in range(num_layers)
        ])
        self.drop = nn.Dropout(dropout) if num_layers > 1 and dropout > 0 else None

    def forward(self, x, lengths):
        B, T, _ = x.shape # B = batch size, T = sequence length, _ = embedding dimension
        device = x.device # Ensure that the hidden states are on the same device as the input
        h = [torch.zeros(B, self.hidden_size, device=device) for _ in range(self.num_layers)] # h = hidden state of the current layer
        c = [torch.zeros(B, self.hidden_size, device=device) for _ in range(self.num_layers)] # c = cell state of the current layer
        outputs = []

        for t in range(T):
            x_t = x[:, t, :]
            active = (t < lengths).unsqueeze(1).to(device)
            inp = x_t
            for layer, cell in enumerate(self.cells):
                h_new, c_new = cell(inp, h[layer], c[layer])
                h[layer] = torch.where(active, h_new, h[layer])
                c[layer] = torch.where(active, c_new, c[layer])
                inp = self.drop(h[layer]) if self.drop and layer < self.num_layers - 1 else h[layer]
            outputs.append(h[-1].unsqueeze(1))

        return torch.cat(outputs, dim=1)


class CipherModel(nn.Module):
    """Embedding -> RNN/LSTM -> FC classification at each timestep."""

    def __init__(self, cipher_vocab_size, plain_vocab_size, embed_dim, hidden_dim,
                 num_layers, dropout, cell_type="rnn"):
        super().__init__()
        self.embedding = nn.Embedding(cipher_vocab_size, embed_dim, padding_idx=0) # embedding matrix of size (cipher_vocab_size, embed_dim)
        rnn_cls = CustomRNN if cell_type == "rnn" else CustomLSTM # CustomRNN or CustomLSTM
        rnn_drop = dropout if num_layers > 1 else 0.0 # dropout probability
        self.rnn = rnn_cls(embed_dim, hidden_dim, num_layers, rnn_drop) # RNN or LSTM
        self.dropout = nn.Dropout(dropout) # dropout layer
        self.fc = nn.Linear(hidden_dim, plain_vocab_size) # linear layer
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.embedding.weight)
        with torch.no_grad():
            self.embedding.weight[0].fill_(0.0) # PAD token = zero vector

        for cell in self.rnn.cells:
            nn.init.xavier_uniform_(cell.W_ih.weight) # Xavier initialization for input weights
            nn.init.zeros_(cell.W_ih.bias) # zero bias for RNN/LSTM
            nn.init.orthogonal_(cell.W_hh.weight) # Orthogonal initialization for recurrent weights
            nn.init.zeros_(cell.W_hh.bias) # zero bias for RNN/LSTM
            if isinstance(cell, LSTMCellManual):
                H = cell.hidden_size
                with torch.no_grad():
                    cell.W_ih.bias.data[H : 2 * H].fill_(1.0) # forget gate bias = 1

        nn.init.xavier_uniform_(self.fc.weight) # Xavier initialization for output weights
        nn.init.zeros_(self.fc.bias) # zero bias for output layer

    def forward(self, cipher_idx, lengths):
        embedded = self.embedding(cipher_idx) # (B, T, E)
        rnn_out = self.rnn(embedded, lengths) # (B, T, H)
        logits = self.fc(self.dropout(rnn_out)) # (B, T, V)
        return logits

    @torch.no_grad()
    def predict(self, cipher_idx, lengths):
        return self.forward(cipher_idx, lengths).argmax(dim=-1)


def build_model(cfg: dict, cell_type: str, device: str = "cpu") -> CipherModel:
    model = CipherModel(
        cipher_vocab_size=cfg["cipher_vocab_size"],
        plain_vocab_size=cfg["plain_vocab_size"],
        embed_dim=cfg["model"]["embed_dim"],
        hidden_dim=cfg["model"]["hidden_dim"],
        num_layers=cfg["model"]["num_layers"],
        dropout=cfg["model"]["dropout"],
        cell_type=cell_type,
    )
    return model.to(device)