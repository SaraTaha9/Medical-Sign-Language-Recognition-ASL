import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class BiGRUClassifier(nn.Module):
    """BiGRU sur séquences de landmarks, pooling masqué (moyenne + max)."""

    def __init__(self, input_dim=383, hidden=64, layers=2, num_classes=10,
                 dropout=0.3, input_dropout=0.1):
        super().__init__()
        self.input_drop = nn.Dropout(input_dropout)
        self.gru = nn.GRU(input_dim, hidden, num_layers=layers, batch_first=True,
                          bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(4 * hidden, num_classes)

    def forward(self, x, lengths):
        B, T, _ = x.shape
        lengths = lengths.to(torch.int64)
        packed = pack_padded_sequence(self.input_drop(x), lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=T)
        valid = (torch.arange(T, device=x.device)[None, :] < lengths[:, None]).unsqueeze(-1)
        mean = (out * valid).sum(1) / lengths.clamp(min=1).unsqueeze(-1)
        mx = out.masked_fill(~valid, float("-inf")).max(1).values
        return self.fc(self.drop(torch.cat([mean, mx], dim=-1)))
