"""Adapter that projects frozen semantic vectors to the branch dimension."""

import torch
import torch.nn as nn


class Adapter(nn.Module):
    """Two linear layers with ReLU and dropout in between, from D (2560 for Qwen3-Embedding-4B) to d."""

    def __init__(self, input_dim, hidden_dim, output_dim, dropout):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.layer2(self.dropout(torch.relu(self.layer1(x))))
