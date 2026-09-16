from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch_geometric.transforms as transforms
from torch_geometric.datasets import (
    Amazon,
    Coauthor,
    HeterophilousGraphDataset,
    Planetoid,
    WikiCS,
)
from torch_geometric.utils import remove_self_loops, to_undirected

FIXED_DATASETS = {
    "amazon-computer",
    "amazon-photo",
    "coauthor-cs",
    "coauthor-physics",
}
PLANETOID_DATASETS = {"cora", "citeseer", "pubmed"}
HETEROPHILY_DATASETS = {
    "amazon-ratings",
    "minesweeper",
    "roman-empire",
    "questions",
    "tolokers",
}


def load_graph(data_root: Path, dataset: str):
    if dataset in PLANETOID_DATASETS:
        return Planetoid(data_root / "Planetoid", dataset)[0]
    if dataset in {"amazon-computer", "amazon-photo"}:
        name = "Computers" if dataset == "amazon-computer" else "Photo"
        return Amazon(data_root / "Amazon", name, transform=transforms.NormalizeFeatures())[0]
    if dataset in {"coauthor-cs", "coauthor-physics"}:
        name = "CS" if dataset == "coauthor-cs" else "Physics"
        return Coauthor(data_root / "Coauthor", name, transform=transforms.NormalizeFeatures())[0]
    if dataset == "wikics":
        return WikiCS(data_root / "wikics")[0]
    if dataset in HETEROPHILY_DATASETS:
        return HeterophilousGraphDataset(data_root, dataset.capitalize())[0]
    raise ValueError(f"unsupported dataset: {dataset}")


def prepare_edges(edge_index: torch.Tensor) -> torch.Tensor:
    undirected = to_undirected(edge_index.detach().cpu().long())
    undirected, _ = remove_self_loops(undirected)
    return undirected.contiguous()


def _indices(mask: torch.Tensor) -> torch.Tensor:
    return torch.where(mask)[0].long().contiguous()


def load_splits(
    data_root: Path,
    dataset: str,
    runs: int,
) -> list[dict[str, torch.Tensor]]:
    if dataset in PLANETOID_DATASETS:
        path = Path(__file__).resolve().parent / "splits" / f"{dataset}_class20_seed123.npz"
        with np.load(path, allow_pickle=False) as payload:
            return [{name: torch.from_numpy(payload[name]).long() for name in ("train", "valid", "test")}]
    if dataset in FIXED_DATASETS:
        path = Path(__file__).resolve().parent / "splits" / f"{dataset}_split.npz"
        with np.load(path, allow_pickle=False) as payload:
            return [{name: torch.from_numpy(payload[name]).long() for name in ("train", "valid", "test")}]
    graph = load_graph(data_root, dataset)
    if dataset == "wikics":
        available = graph.train_mask.size(1)
        if runs > available:
            raise ValueError(f"WikiCS provides {available} splits")
        return [
            {
                "train": _indices(graph.train_mask[:, run]),
                "valid": _indices(graph.val_mask[:, run] | graph.stopping_mask[:, run]),
                "test": _indices(graph.test_mask),
            }
            for run in range(runs)
        ]
    if dataset in HETEROPHILY_DATASETS:
        available = graph.train_mask.size(1)
        if runs > available:
            raise ValueError(f"{dataset} provides {available} splits")
        return [
            {
                "train": _indices(graph.train_mask[:, run]),
                "valid": _indices(graph.val_mask[:, run]),
                "test": _indices(graph.test_mask[:, run]),
            }
            for run in range(runs)
        ]
    raise ValueError(f"unsupported split protocol: {dataset}")


def select_split(
    splits: list[dict[str, torch.Tensor]],
    dataset: str,
    run: int,
) -> dict[str, torch.Tensor]:
    return splits[0] if dataset in PLANETOID_DATASETS | FIXED_DATASETS else splits[run]
