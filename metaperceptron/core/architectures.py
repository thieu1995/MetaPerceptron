"""Feed-forward blocks used by the MLP estimators."""

from torch import nn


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
