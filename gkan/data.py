"""Cora loading, feature truncation, normalization and splits."""

import hashlib
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

_URL = "https://raw.githubusercontent.com/tkipf/pygcn/master/data/cora/"
_SHA256 = {
    "cora.content": "b8ebed0fd45e53995abafd1b70cf6a9fcc8f86abc5826d69b97fe6ca46e9c8ee",
    "cora.cites": "ec1a372391b7f0f60a6aff0084e8abd8f19f0faa7e1f2441a41c492042d5945e",
}


@dataclass
class GraphData:
    x: Tensor
    y: Tensor
    adj: Tensor  # normalized, sparse
    train: Tensor
    val: Tensor
    test: Tensor

    @property
    def num_classes(self) -> int:
        return int(self.y.max()) + 1

    def to(self, device) -> "GraphData":
        return replace(self, **{k: v.to(device) for k, v in vars(self).items()})


def normalized_adjacency(edges: Tensor, num_nodes: int) -> Tensor:
    """D^-1/2 (A + I) D^-1/2 for an undirected graph. `edges` has shape (E, 2)."""
    loops = torch.arange(num_nodes)
    row = torch.cat([edges[:, 0], edges[:, 1], loops])
    col = torch.cat([edges[:, 1], edges[:, 0], loops])
    # Deduplicate, so reciprocal citations and self-citations count once.
    index = torch.unique(torch.stack([row, col]), dim=1)
    degree = torch.bincount(index[0], minlength=num_nodes).float()
    values = (degree[index[0]] * degree[index[1]]).rsqrt()
    return torch.sparse_coo_tensor(
        index, values, (num_nodes, num_nodes), check_invariants=True
    ).coalesce()


def make_split(name: str, num_nodes: int, seed: int = 0) -> tuple[Tensor, Tensor, Tensor]:
    """Return train, val and test node indices.

    "figures": first 140 nodes / 200-499 / 500-1499, in file order (see README).
    "text": a random 1000 / 200 / 300 split drawn from `seed`, the sizes in Section 4.
    """
    if name == "figures":
        return torch.arange(140), torch.arange(200, 500), torch.arange(500, 1500)
    if name == "text":
        order = torch.randperm(num_nodes, generator=torch.Generator().manual_seed(seed))
        return order[:1000], order[1000:1200], order[1200:1500]
    raise ValueError(f"unknown split: {name}")


def _fetch(root: Path, name: str) -> Path:
    path = root / name
    if not path.exists():
        root.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(_URL + name, timeout=60) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != _SHA256[name]:
            raise RuntimeError(f"checksum mismatch for {name}")
        path.write_bytes(content)
    return path


def load_cora(
    root: str | Path = "data/cora",
    num_features: int | None = None,
    split: str = "figures",
    split_seed: int = 0,
    row_normalize: bool = False,
) -> GraphData:
    """Load Cora, keeping only the first `num_features` of its 1,433 word features.

    `row_normalize` divides each document by its total word count over all 1,433 features,
    before truncation. That leaves the kept features small, around 0.05.
    """
    root = Path(root)
    rows = np.loadtxt(_fetch(root, "cora.content"), dtype=str)
    x = torch.from_numpy(rows[:, 1:-1].astype(np.float32))
    if row_normalize:
        x = x / x.sum(dim=1, keepdim=True).clamp(min=1)
    x = x[:, :num_features]
    y = torch.from_numpy(np.unique(rows[:, -1], return_inverse=True)[1]).long()

    node = {paper: i for i, paper in enumerate(rows[:, 0])}
    cites = np.loadtxt(_fetch(root, "cora.cites"), dtype=str)
    edges = torch.tensor([[node[a], node[b]] for a, b in cites])

    train, val, test = make_split(split, len(rows), split_seed)
    return GraphData(x, y, normalized_adjacency(edges, len(rows)), train, val, test)
