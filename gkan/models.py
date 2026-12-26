"""GKAN Architectures 1 and 2, and the GCN baseline. All models return logits."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .kan_layer import KANLayer


class GKAN(nn.Module):
    """Graph Kolmogorov-Arnold Network with layer sizes `dims`, e.g. [100, 16, 7].

    architecture=1 aggregates first: H' = KANLayer(A_hat H)   (Eq. 5)
    architecture=2 aggregates last:  H' = A_hat KANLayer(H)   (Eq. 6)
    """

    def __init__(
        self, dims: Sequence[int], architecture: int = 2, grid_size: int = 3, degree: int = 1
    ):
        super().__init__()
        if architecture not in (1, 2):
            raise ValueError("architecture must be 1 or 2")
        self.architecture = architecture
        self.layers = nn.ModuleList(
            KANLayer(a, b, grid_size, degree) for a, b in zip(dims[:-1], dims[1:])
        )

    def _propagate(self, x: Tensor, adj: Tensor, update_grid: bool) -> Tensor:
        for layer in self.layers:
            if self.architecture == 1:
                x = torch.sparse.mm(adj, x)
            if update_grid:
                layer.update_grid(x)
            x = layer(x)
            if self.architecture == 2:
                x = torch.sparse.mm(adj, x)
        return x

    def forward(self, x: Tensor, adj: Tensor) -> Tensor:
        return self._propagate(x, adj, update_grid=False)

    @torch.no_grad()
    def update_grid(self, x: Tensor, adj: Tensor) -> None:
        """Refit every layer's spline grid to its current input activations."""
        self._propagate(x, adj, update_grid=True)


class GCN(nn.Module):
    """Kipf & Welling GCN (Eq. 4), without dropout."""

    def __init__(self, dims: Sequence[int]):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: Tensor, adj: Tensor) -> Tensor:
        for i, layer in enumerate(self.layers):
            if i > 0:
                x = F.relu(x)
            x = torch.sparse.mm(adj, layer(x))
        return x


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
