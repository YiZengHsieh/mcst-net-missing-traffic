"""MCST-Net and the neural baselines / ablations used in the paper.

MCST-Net (full):
  1. Mask-aware input: observed values are combined with a learnable fill
     vector, and the binary mask is appended as an extra channel together
     with a time-since-last-observation (delta) channel.
  2. Diffusion graph convolution with a fixed top-k correlation adjacency
     (two hops, forward random-walk normalization).
  3. A GRU encodes the 12 input steps per node; a horizon-wise linear head
     emits the 12 forecast steps for every node.
Ablations are flags of the same class:
  use_graph=False  -> w/o graph (per-node GRU only)
  use_mask=False   -> w/o mask (zero fill, no mask/delta channels, and the
                      training loop feeds clean inputs: see train.py)
Baselines: GRUZero (plain GRU on zero-filled inputs), TCNLite (dilated
temporal convolutions, no graph).
Split-conformal calibration is implemented in train.py (per-horizon
quantile of absolute calibration residuals), not in the network.
"""
import torch
import torch.nn as nn


class DiffusionConv(nn.Module):
    def __init__(self, in_dim, out_dim, hops=2):
        super().__init__()
        self.hops = hops
        self.lin = nn.Linear(in_dim * (hops + 1), out_dim)

    def forward(self, x, adj):
        # x: (B, T, N, F); adj: (N, N) row-normalized
        feats = [x]
        h = x
        for _ in range(self.hops):
            h = torch.einsum("nm,btmf->btnf", adj, h)
            feats.append(h)
        return self.lin(torch.cat(feats, dim=-1))


class MCSTNet(nn.Module):
    def __init__(self, n_nodes, adj, hidden=32, seq_out=12,
                 use_graph=True, use_mask=True):
        super().__init__()
        self.use_graph = use_graph
        self.use_mask = use_mask
        in_ch = 3 if use_mask else 1  # value, mask, delta
        self.fill = nn.Parameter(torch.zeros(1))
        self.input_proj = nn.Linear(in_ch, hidden)
        self.gconv = DiffusionConv(hidden, hidden) if use_graph else nn.Identity()
        self.adj = None
        if adj is not None:
            self.register_buffer("adj_buf", torch.tensor(adj))
            self.adj = self.adj_buf
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, seq_out)
        self.n_nodes = n_nodes
        self.hidden = hidden

    def forward(self, x, mask, delta):
        # x, mask, delta: (B, T, N) normalized space
        if self.use_mask:
            filled = x * mask + self.fill * (1.0 - mask)
            inp = torch.stack([filled, mask, delta], dim=-1)
        else:
            inp = (x * mask).unsqueeze(-1)
        B, T, N, F = inp.shape
        h = self.input_proj(inp)
        if self.use_graph:
            h = torch.relu(self.gconv(h, self.adj))
        h = h.permute(0, 2, 1, 3).reshape(B * N, T, self.hidden)
        _, hn = self.gru(h)
        out = self.head(hn[-1])  # (B*N, seq_out)
        return out.reshape(B, N, -1).permute(0, 2, 1)  # (B, seq_out, N)


class GRUZero(nn.Module):
    def __init__(self, n_nodes, hidden=32, seq_out=12):
        super().__init__()
        self.proj = nn.Linear(1, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, seq_out)
        self.n_nodes, self.hidden = n_nodes, hidden

    def forward(self, x, mask, delta):
        inp = (x * mask).unsqueeze(-1)
        B, T, N, F = inp.shape
        h = self.proj(inp).permute(0, 2, 1, 3).reshape(B * N, T, self.hidden)
        _, hn = self.gru(h)
        return self.head(hn[-1]).reshape(B, N, -1).permute(0, 2, 1)


class TCNLite(nn.Module):
    def __init__(self, n_nodes, hidden=32, seq_out=12):
        super().__init__()
        self.conv1 = nn.Conv1d(1, hidden, 3, padding=2, dilation=1)
        self.conv2 = nn.Conv1d(hidden, hidden, 3, padding=4, dilation=2)
        self.conv3 = nn.Conv1d(hidden, hidden, 3, padding=8, dilation=4)
        self.head = nn.Linear(hidden, seq_out)
        self.n_nodes, self.hidden = n_nodes, hidden

    def forward(self, x, mask, delta):
        inp = (x * mask)  # (B,T,N)
        B, T, N = inp.shape
        h = inp.permute(0, 2, 1).reshape(B * N, 1, T)
        h = torch.relu(self.conv1(h))[:, :, :T]
        h = torch.relu(self.conv2(h))[:, :, :T]
        h = torch.relu(self.conv3(h))[:, :, :T]
        last = h[:, :, -1]
        return self.head(last).reshape(B, N, -1).permute(0, 2, 1)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
