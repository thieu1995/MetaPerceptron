"""Feed-forward blocks used by the MLP estimators."""

from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F


def _member_signs(ensemble_size, in_features):
    return torch.empty(ensemble_size, in_features).bernoulli_(0.5).mul_(2).sub_(1)


class ResidualBlock(nn.Module):
    """Pre-normalized dense block with a learned shortcut when widths differ."""

    def __init__(self, in_features, out_features, activation, dropout):
        super().__init__()
        activation_width = 2 * out_features if isinstance(activation, nn.GLU) else out_features
        self.branch = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Linear(in_features, activation_width),
            activation,
            nn.Dropout(dropout),
            nn.Linear(out_features, out_features),
            nn.Dropout(dropout),
        )
        self.shortcut = nn.Identity() if in_features == out_features else nn.Linear(in_features, out_features, bias=False)

    def forward(self, X):
        return self.shortcut(X) + self.branch(X)


class BatchEnsembleLinear(nn.Module):
    """A shared linear weight matrix with a rank-one adapter per member."""

    def __init__(self, in_features, out_features, ensemble_size, first=False):
        super().__init__()
        bound = 1 / sqrt(in_features)
        weight = torch.empty(out_features, in_features).uniform_(-bound, bound)
        self.weight = nn.Parameter(weight)

        input_scale = _member_signs(ensemble_size, in_features) if first else torch.ones(ensemble_size, in_features)
        self.input_scale = nn.Parameter(input_scale)
        self.output_scale = nn.Parameter(torch.ones(ensemble_size, out_features))
        shared_bias = torch.empty(out_features).uniform_(-bound, bound)
        self.bias = nn.Parameter(shared_bias.expand(ensemble_size, -1).clone())

    def forward(self, X):
        return F.linear(X * self.input_scale, self.weight) * self.output_scale + self.bias


class MemberInputScaling(nn.Module):
    """Learn a feature scale for each member before any shared linear layer."""

    def __init__(self, in_features, ensemble_size):
        super().__init__()
        self.scale = nn.Parameter(_member_signs(ensemble_size, in_features))

    def forward(self, X):
        return X * self.scale


class EnsembleHead(nn.Module):
    """An independent prediction head for each ensemble member."""

    def __init__(self, in_features, out_features, ensemble_size):
        super().__init__()
        bound = 1 / sqrt(in_features)
        self.weight = nn.Parameter(torch.empty(ensemble_size, out_features, in_features).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(ensemble_size, out_features).uniform_(-bound, bound))

    def forward(self, X):
        return torch.einsum("bki,koi->bko", X, self.weight) + self.bias
