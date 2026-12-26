"""Run the paper's experiments on Cora and write experiments/results.json.

    python experiments/run.py [--seeds 10] [--workers 4]

"matched": the training regime inferred from the paper's figures (see README).
"tuned":   learning rate, weight decay and input scaling are chosen for each model
           separately, by validation loss. "tuned_text" reuses those choices on random
           1000/200/300 splits.
"""

import argparse
import itertools
import json
import multiprocessing as mp
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean

import torch

from gkan import GCN, GKAN, count_parameters
from gkan.data import load_cora
from gkan.train import TrainConfig, train


def gkan(architecture, k, g, h, features=100):
    return dict(features=features, architecture=architecture, k=k, g=g, h=h)


def gcn(h, features=100):
    return dict(features=features, architecture=None, k=None, g=None, h=h)


TABLES = [
    gcn(205),
    *(gkan(a, 1, 10, 16) for a in (1, 2)),
    *(gkan(a, 2, 9, 16) for a in (1, 2)),
    gcn(104, 200),
    *(gkan(a, 2, 2, 17, 200) for a in (1, 2)),
    *(gkan(a, 1, 2, 20, 200) for a in (1, 2)),
]
FIGURES = [
    gcn(100),
    gkan(1, 1, 3, 16),
    gkan(2, 1, 3, 16),
    *(gkan(2, 1, g, 16) for g in (7, 11)),
    *(gkan(2, k, 3, 16) for k in (2, 3)),
    *(gkan(2, 1, 3, h) for h in (8, 12)),
]
MATCHED = dict(row_normalize=True, lr=0.01, weight_decay=5e-4, epochs=100)
SEARCH = [
    dict(row_normalize=r, lr=lr, weight_decay=wd, epochs=200)
    for r, lr, wd in itertools.product((False, True), (0.01, 0.03), (5e-4, 5e-3))
]
SEARCH_SEEDS = range(100, 103)  # disjoint from the reporting seeds


@lru_cache(maxsize=None)
def get_data(features, row_normalize, split, split_seed):
    return load_cora("data/cora", features, split, split_seed, row_normalize)


def run_one(job):
    model_spec, setting, split, seed, keep_history = job
    data = get_data(
        model_spec["features"], setting["row_normalize"], split, seed if split == "text" else 0
    )
    torch.manual_seed(seed)
    if model_spec["architecture"] is None:
        model = GCN([model_spec["features"], model_spec["h"], data.num_classes])
    else:
        model = GKAN(
            [model_spec["features"], model_spec["h"], data.num_classes],
            model_spec["architecture"],
            grid_size=model_spec["g"],
            degree=model_spec["k"],
        )
    config = TrainConfig(
        epochs=setting["epochs"], lr=setting["lr"], weight_decay=setting["weight_decay"]
    )
    result = train(model, data, config)
    return dict(
        model=model_spec,
        parameters=count_parameters(model),
        setting=setting,
        split=split,
        seed=seed,
        best_epoch=result.best_epoch,
        best=result.best,
        final=result.final,
        history=result.history if keep_history else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("experiments/results.json"))
    args = parser.parse_args()
    seeds = range(args.seeds)
    load_cora()  # download once, before the workers start

    context = mp.get_context("spawn")
    with context.Pool(args.workers, torch.set_num_threads, (1,)) as pool:

        def run(jobs, label):
            print(f"{label}: {len(jobs)} runs", flush=True)
            return pool.map(run_one, jobs, chunksize=1)

        results = {}
        results["matched"] = run(
            [(m, MATCHED, "figures", s, False) for m in TABLES for s in seeds], "matched"
        )
        results["figures"] = run(
            [(m, MATCHED, "figures", s, True) for m in FIGURES for s in seeds], "figures"
        )

        search = run(
            [(m, c, "figures", s, False) for m in TABLES for c in SEARCH for s in SEARCH_SEEDS],
            "search",
        )
        losses = defaultdict(list)
        for r in search:
            losses[json.dumps(r["model"]), json.dumps(r["setting"])].append(r["best"]["val_loss"])
        chosen = [
            min(SEARCH, key=lambda c: mean(losses[json.dumps(m), json.dumps(c)])) for m in TABLES
        ]
        for name, split in (("tuned", "figures"), ("tuned_text", "text")):
            results[name] = run(
                [(m, c, split, s, False) for m, c in zip(TABLES, chosen) for s in seeds], name
            )

    # Average the curves over seeds to keep the results file small.
    curves = defaultdict(list)
    for r in results["figures"]:
        curves[json.dumps(r["model"])].append(r.pop("history"))
    results["curves"] = [
        dict(
            model=json.loads(model),
            history={
                key: [round(mean(v), 4) for v in zip(*(h[key] for h in histories))]
                for key in histories[0]
            },
        )
        for model, histories in curves.items()
    ]
    for name in ("matched", "figures", "tuned", "tuned_text"):
        for r in results[name]:
            r.pop("history", None)
    args.output.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
