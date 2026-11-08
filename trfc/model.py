"""Adapted from upstream train_dyn_transformer.py; no visual branch."""
import math

import torch
from torch import nn


class DynamicsEstimator(nn.Module):
    def __init__(self, feature_dim, seq_len, d_model=128, nhead=8, num_layers=4,
                 dim_feedforward=2048, out_dim=128, dropout=0.1,
                 head_dropout=0.2, positional_encoding=True):
        super().__init__()
        self.feature_dim = feature_dim
        self.seq_len = seq_len
        self.input_proj = nn.Linear(feature_dim, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        # TransformerEncoder clones one layer: independently initialize each layer.
        for block in self.transformer.layers:
            for p in block.parameters():
                if p.ndim > 1:
                    nn.init.xavier_uniform_(p)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, out_dim)
        self.regressor = nn.Sequential(
            nn.Linear(out_dim, 128), nn.ReLU(), nn.Dropout(head_dropout), nn.Linear(128, 1),
        )
        pe = torch.zeros(seq_len, d_model)
        if positional_encoding:
            position = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
            scale = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
            pe[:, 0::2] = torch.sin(position * scale)
            pe[:, 1::2] = torch.cos(position * scale)
        self.register_buffer("positions", pe.unsqueeze(0))

    def forward(self, x):
        # Only past/current observations: [B, T, C] -> current-time scalar mu.
        if x.ndim != 3 or x.shape[1:] != (self.seq_len, self.feature_dim):
            raise ValueError(f"Expected [B, {self.seq_len}, {self.feature_dim}], got {tuple(x.shape)}")
        x = self.input_proj(x) + self.positions
        x = self.transformer(x).mean(dim=1)
        return self.regressor(self.fc(self.dropout(x))).squeeze(-1)


def build_model(config):
    return DynamicsEstimator(len(config["features"]), config["data"]["seq_len"], **config["model"])
