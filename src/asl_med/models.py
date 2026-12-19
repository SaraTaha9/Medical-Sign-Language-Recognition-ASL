"""Small sequence models for landmark-based sign classification (PyTorch)."""

from __future__ import annotations

import torch
from torch import nn


class AttentionPool(nn.Module):
    """Learned weighted average over time."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B,T,D) -> (B,D)
        w = torch.softmax(self.score(x).squeeze(-1), dim=1)
        return (x * w.unsqueeze(-1)).sum(dim=1)


class LandmarkGRU(nn.Module):
    """Frame MLP -> 2-layer bidirectional GRU -> attention pooling -> classifier."""

    def __init__(self, in_dim: int, n_classes: int, hidden: int = 96, dropout: float = 0.4) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout))
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True,
                          bidirectional=True, dropout=dropout)
        self.pool = AttentionPool(2 * hidden)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B,T,F)
        x = self.proj(self.norm(x))
        x, _ = self.gru(x)
        return self.head(self.pool(x))


class LandmarkTCN(nn.Module):
    """Temporal 1-D CNN alternative (used for the model comparison)."""

    def __init__(self, in_dim: int, n_classes: int, hidden: int = 96, dropout: float = 0.4) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        def block(i, o, d):
            return nn.Sequential(
                nn.Conv1d(i, o, kernel_size=3, padding=d, dilation=d),
                nn.BatchNorm1d(o), nn.GELU(), nn.Dropout(dropout))
        self.net = nn.Sequential(block(in_dim, hidden, 1), block(hidden, hidden, 2), block(hidden, hidden, 4))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B,T,F)
        x = self.net(self.norm(x).transpose(1, 2))          # (B,H,T)
        return self.head(torch.cat([x.mean(-1), x.amax(-1)], dim=1))


def build_model(name: str, in_dim: int, n_classes: int, **kw) -> nn.Module:
    return {"gru": LandmarkGRU, "tcn": LandmarkTCN}[name](in_dim, n_classes, **kw)
