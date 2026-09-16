from __future__ import annotations

import gc

import torch
from torch_geometric.data import Data


def accuracy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    index: torch.Tensor,
) -> float:
    return float((logits[index].argmax(dim=-1) == labels[index]).float().mean())


@torch.no_grad()
def evaluate(
    model,
    graph: Data,
    split: dict[str, torch.Tensor],
    full_degree: torch.Tensor | None,
    full_topology_t: torch.Tensor | None,
    device: torch.device,
    *,
    use_cpu: bool,
) -> tuple[float, float, float]:
    evaluation_device = torch.device("cpu") if use_cpu else device
    model.to(evaluation_device)
    model.eval()
    model.clear_graph_cache()
    features = graph.x.to(evaluation_device)
    edge_index = graph.edge_index.to(evaluation_device)
    labels = graph.y.to(evaluation_device)
    degree = None if full_degree is None else full_degree.to(evaluation_device)
    coordinate = (
        None if full_topology_t is None else full_topology_t.to(evaluation_device)
    )
    indices = {name: value.to(evaluation_device) for name, value in split.items()}
    logits = model(features, edge_index, degree, coordinate)
    scores = tuple(
        accuracy(logits, labels, indices[name])
        for name in ("train", "valid", "test")
    )
    del logits, features, edge_index, labels, degree, coordinate, indices
    model.clear_graph_cache()
    gc.collect()
    return scores
