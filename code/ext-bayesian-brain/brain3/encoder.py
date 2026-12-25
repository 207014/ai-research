from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class DilatedTextEncoder(nn.Module):
    """Pure-text encoder adapted from the best path in ``brain_torch.py``.

    We keep the proven dilated Conv1d idea, but package it as a normal Module so
    the optimizer/checkpoint path is standard PyTorch.  The final time position
    is the causal summary of the available left context.
    """

    def __init__(
        self,
        vocab_size: int,
        dim: int,
        *,
        channels: int = 128,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
        residual_dilations: tuple[int, ...] = (),
        identity_bypass: bool = False,
        padding_idx: int = 0,
    ) -> None:
        super().__init__()
        if vocab_size <= 1 or dim <= 0 or channels <= 0:
            raise ValueError("vocab_size/dim/channels must be positive")
        if not dilations or any(int(item) <= 0 for item in dilations):
            raise ValueError("dilations must contain positive integers")
        if any(int(item) <= 0 for item in residual_dilations):
            raise ValueError("residual_dilations must contain positive integers")
        self.vocab_size = int(vocab_size)
        self.dim = int(dim)
        self.channels = int(channels)
        self.dilations = tuple(int(item) for item in dilations)
        self.residual_dilations = tuple(int(item) for item in residual_dilations)
        self.identity_bypass = bool(identity_bypass)
        self.embedding = nn.Embedding(vocab_size, dim, padding_idx=padding_idx)
        if self.identity_bypass:
            self.identity_residual_gate = nn.Parameter(torch.zeros(dim))
        else:
            self.register_parameter("identity_residual_gate", None)
        layers: list[nn.Module] = []
        in_channels = dim
        for dilation in self.dilations:
            layers.append(
                nn.Conv1d(
                    in_channels,
                    channels,
                    kernel_size=3,
                    padding=dilation,
                    dilation=dilation,
                )
            )
            in_channels = channels
        self.convs = nn.ModuleList(layers)
        self.proj = nn.Conv1d(channels, dim, kernel_size=1)
        self.residual_convs = nn.ModuleList([
            nn.Conv1d(
                channels,
                channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
            )
            for dilation in self.residual_dilations
        ])
        self.reset_parameters()

    @property
    def receptive_field(self) -> int:
        return 1 + 2 * (sum(self.dilations) + sum(self.residual_dilations))

    def reset_parameters(self) -> None:
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.10)
        if self.embedding.padding_idx is not None:
            with torch.no_grad():
                self.embedding.weight[self.embedding.padding_idx].zero_()
        for layer in self.convs:
            nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        nn.init.xavier_uniform_(self.proj.weight)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)
        # Context extension is function-preserving at birth: x is already
        # non-negative after the base ReLU stack, so ReLU(x + 0) == x exactly.
        for layer in self.residual_convs:
            nn.init.zeros_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        # Preserve the full-dimensional current-token identity outside the
        # 128-channel contextual bottleneck.  The zero gate keeps migration
        # exactly function-preserving; training decides how much identity to use.
        if self.identity_residual_gate is not None:
            nn.init.zeros_(self.identity_residual_gate)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Legacy last-position path kept for fair old-model A/B runs."""
        if tokens.ndim != 2:
            raise ValueError("tokens must have shape [batch, context]")
        token_embedding = self.embedding(tokens).transpose(1, 2)
        x = token_embedding
        for layer in self.convs:
            x = torch.relu(layer(x))
        for layer in self.residual_convs:
            x = torch.relu(x + layer(x))
        x = self.proj(x)
        if self.identity_residual_gate is not None:
            x = x + token_embedding * self.identity_residual_gate.view(1, -1, 1)
        return x[:, :, -1]

    def forward_sequence(self, tokens: torch.Tensor) -> torch.Tensor:
        """Strictly causal local features for every token: [B,T] -> [B,T,D].

        ``nn.Conv1d(padding=dilation)`` pads on both sides.  That is acceptable
        for the legacy code that consumes only the final position, but it would
        leak future tokens if intermediate positions were used for block LM.
        This path therefore pads only on the left by ``2*dilation`` for a
        kernel of width three and reuses the exact same learned convolution
        weights.
        """
        if tokens.ndim != 2:
            raise ValueError("tokens must have shape [batch, time]")
        token_embedding = self.embedding(tokens).transpose(1, 2)
        x = token_embedding
        for layer, dilation in zip(self.convs, self.dilations):
            x = F.pad(x, (2 * dilation, 0))
            x = F.conv1d(
                x,
                layer.weight,
                layer.bias,
                stride=1,
                padding=0,
                dilation=dilation,
            )
            x = torch.relu(x)
        for layer, dilation in zip(self.residual_convs, self.residual_dilations):
            residual = x
            y = F.pad(x, (2 * dilation, 0))
            y = F.conv1d(
                y,
                layer.weight,
                layer.bias,
                stride=1,
                padding=0,
                dilation=dilation,
            )
            x = torch.relu(residual + y)
        x = self.proj(x)
        if self.identity_residual_gate is not None:
            x = x + token_embedding * self.identity_residual_gate.view(1, -1, 1)
        return x.transpose(1, 2)
