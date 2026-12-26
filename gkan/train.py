"""Full-batch semi-supervised training."""

from dataclasses import dataclass, field

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .data import GraphData
from .models import GKAN


@dataclass
class TrainConfig:
    epochs: int = 200
    lr: float = 0.01
    weight_decay: float = 5e-4
    grid_update_every: int = 5  # 0 disables grid updates
    grid_update_until: int = 50


@dataclass
class TrainResult:
    """Metrics at the epoch with the lowest validation loss, plus full curves.

    Entry e of each curve is measured after e optimizer steps, so entry 0 is the untrained
    model and the last entry is the final one.
    """

    best_epoch: int
    best: dict[str, float]
    history: dict[str, list[float]] = field(repr=False)

    @property
    def final(self) -> dict[str, float]:
        return {key: values[-1] for key, values in self.history.items()}


@torch.no_grad()
def compute_metrics(logits: Tensor, data: GraphData) -> dict[str, float]:
    metrics = {}
    for name in ("train", "val", "test"):
        nodes = getattr(data, name)
        metrics[f"{name}_loss"] = F.cross_entropy(logits[nodes], data.y[nodes]).item()
        metrics[f"{name}_acc"] = (logits[nodes].argmax(1) == data.y[nodes]).float().mean().item()
    return metrics


def train(model: nn.Module, data: GraphData, config: TrainConfig) -> TrainResult:
    """Train with Adam. Model selection uses the validation set only, never the test set."""
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    history: dict[str, list[float]] = {}
    for step in range(config.epochs + 1):
        if (
            isinstance(model, GKAN)
            and config.grid_update_every
            and step < min(config.grid_update_until, config.epochs)
            and step % config.grid_update_every == 0
        ):
            model.update_grid(data.x, data.adj)

        # The models have no dropout, so one forward pass gives both metrics and gradients.
        logits = model(data.x, data.adj)
        for key, value in compute_metrics(logits, data).items():
            history.setdefault(key, []).append(value)
        if step < config.epochs:
            optimizer.zero_grad()
            F.cross_entropy(logits[data.train], data.y[data.train]).backward()
            optimizer.step()

    best_epoch = min(range(config.epochs + 1), key=history["val_loss"].__getitem__)
    best = {key: values[best_epoch] for key, values in history.items()}
    return TrainResult(best_epoch, best, history)
