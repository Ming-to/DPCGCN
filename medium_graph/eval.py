from __future__ import annotations

import torch
from sklearn.metrics import roc_auc_score


def evaluate_metric(
    logits: torch.Tensor,
    labels: torch.Tensor,
    metric: str,
) -> float:
    if metric == "acc":
        return float((logits.argmax(dim=-1) == labels).float().mean())
    probability = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
    return float(roc_auc_score(labels.detach().cpu().numpy(), probability))


@torch.no_grad()
def evaluate(
    model,
    features: torch.Tensor,
    edge_index: torch.Tensor,
    labels: torch.Tensor,
    split: dict[str, torch.Tensor],
    metric: str,
) -> tuple[float, float, float]:
    model.eval()
    logits = model(features, edge_index)
    return tuple(
        evaluate_metric(logits[split[name]], labels[split[name]], metric)
        for name in ("train", "valid", "test")
    )
