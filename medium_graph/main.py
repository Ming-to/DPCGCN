#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


GRAPH_ROOT = Path(__file__).resolve().parent
RELEASE_ROOT = GRAPH_ROOT.parent
if str(RELEASE_ROOT) not in sys.path:
    sys.path.insert(0, str(RELEASE_ROOT))

from dataset import (
    PLANETOID_DATASETS,
    load_graph,
    load_splits,
    prepare_edges,
    select_split,
)
from eval import evaluate
from initialization import reset_paper_stream
from logger import Logger
from parse import parse_method, parser_add_main_args


DATASETS = {
    "amazon-computer",
    "amazon-photo",
    "coauthor-cs",
    "coauthor-physics",
    "wikics",
    "cora",
    "citeseer",
    "pubmed",
    "amazon-ratings",
    "minesweeper",
    "roman-empire",
    "questions",
    "tolokers",
}


def fix_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def replay_planetoid_rng(
    labels: torch.Tensor,
    expected: dict[str, torch.Tensor],
) -> None:
    train_indices: list[int] = []
    remaining_indices: list[int] = []
    all_indices = torch.arange(labels.size(0))
    for class_label in labels.unique():
        class_indices = all_indices[labels == class_label]
        permutation = class_indices[torch.randperm(class_indices.numel())]
        train_indices.extend(permutation[:20].tolist())
        remaining_indices.extend(permutation[20:].tolist())
    remaining = torch.tensor(remaining_indices, dtype=torch.long)
    remaining = remaining[torch.randperm(remaining.numel())]
    replayed = {
        "train": torch.tensor(train_indices, dtype=torch.long),
        "valid": remaining[:500],
        "test": remaining[500:1500],
    }
    for name in ("train", "valid", "test"):
        if not torch.equal(replayed[name], expected[name]):
            raise RuntimeError(f"Planetoid split RNG replay failed for {name}")


def optimizer_for(model, lr: float, weight_decay: float, m_tau: float):
    alpha_parameters = tuple(model.alpha_parameters())
    flow_parameters = tuple(model.flow_parameters())
    excluded = {id(parameter) for parameter in alpha_parameters + flow_parameters}
    regular = [parameter for parameter in model.parameters() if id(parameter) not in excluded]
    groups = [{"params": regular, "lr": lr, "weight_decay": weight_decay}]
    if alpha_parameters:
        groups.append({"params": list(alpha_parameters), "lr": lr, "weight_decay": 0.0})
    if flow_parameters:
        groups.append({"params": list(flow_parameters), "lr": lr * m_tau, "weight_decay": 0.0})
    return torch.optim.Adam(groups)


def configuration(args: argparse.Namespace) -> dict[str, object]:
    return {
        "dataset": args.dataset,
        "runs": args.runs,
        "hidden_channels": args.hidden_channels,
        "local_layers": args.local_layers,
        "dropout": args.dropout,
        "epochs": args.epochs,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "alpha0": args.alpha0,
        "lambda0": args.lambda0,
        "m_tau": args.m_tau if args.sgef else None,
        "sgef": args.sgef,
        "pre_linear": args.pre_linear,
        "residual": args.res,
        "layer_norm": args.ln,
        "batch_norm": args.bn,
        "metric": args.metric,
        "seed": args.seed,
        "seed_policy": "tunedgnn_stream_v1",
        "initialization_protocol": "classic_gnn_paired_stream_v1",
        "conda_environment": os.environ.get("CONDA_DEFAULT_ENV"),
        "python_executable": sys.executable,
        "alpha_parameterization": "direct_projected_[0,1]",
        "lambda_parameterization": "tanh",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="DPC-GCN medium-graph training")
    parser_add_main_args(parser)
    args = parser.parse_args()
    if args.dataset not in DATASETS:
        parser.error(f"unsupported dataset: {args.dataset}")
    if args.runs < 1 or args.runs > 5 or args.epochs < 1:
        parser.error("runs must be between 1 and 5; epochs must be positive")
    if args.ln and args.bn:
        parser.error("--ln and --bn are mutually exclusive")
    if args.display_step < 1 or args.m_tau <= 0:
        parser.error("display_step and m_tau must be positive")
    expected_metric = "rocauc" if args.dataset in {"minesweeper", "questions", "tolokers"} else "acc"
    if args.metric is None:
        args.metric = expected_metric
    if args.metric != expected_metric:
        parser.error(f"{args.dataset} uses metric {expected_metric}")
    expected_seed = 123 if args.dataset in PLANETOID_DATASETS else 42
    if args.seed is None:
        args.seed = expected_seed
    if args.seed != expected_seed:
        parser.error(f"{args.dataset} uses canonical base seed {expected_seed}")
    run_configuration = configuration(args)
    print(json.dumps(run_configuration, indent=2), flush=True)
    if args.dry_run:
        return

    fix_seed(args.seed)
    graph = load_graph(args.data_dir, args.dataset)
    labels_cpu = graph.y.detach().cpu().view(-1).long()
    splits = load_splits(args.data_dir, args.dataset, args.runs)
    if args.dataset in PLANETOID_DATASETS:
        replay_planetoid_rng(labels_cpu, splits[0])
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else f"cuda:{args.device}"
    )
    features = graph.x.detach().float().to(device)
    labels = labels_cpu.to(device)
    edge_index = prepare_edges(graph.edge_index).to(device)
    model = parse_method(
        args,
        features.size(1),
        int(labels_cpu.max()) + 1,
        device,
    )
    logger = Logger(args.runs)

    for run in range(args.runs):
        split = {
            name: index.to(device)
            for name, index in select_split(splits, args.dataset, run).items()
        }
        reset_paper_stream(model)
        optimizer = optimizer_for(model, args.lr, args.weight_decay, args.m_tau)
        best_validation = float("-inf")
        best_state = None
        for epoch in range(1, args.epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            logits = model(features, edge_index)
            if args.dataset == "questions":
                target = F.one_hot(
                    labels,
                    num_classes=int(labels.max()) + 1,
                ).float()
                loss = F.binary_cross_entropy_with_logits(
                    logits[split["train"]],
                    target[split["train"]],
                )
            else:
                loss = F.cross_entropy(
                    logits[split["train"]],
                    labels[split["train"]],
                )
            loss.backward()
            optimizer.step()
            model.project_alphas_()
            scores = evaluate(
                model,
                features,
                edge_index,
                labels,
                split,
                args.metric,
            )
            logger.add_result(run, epoch, float(loss.detach()), scores)
            if scores[1] > best_validation:
                best_validation = scores[1]
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                }
            if epoch == 1 or epoch % args.display_step == 0 or epoch == args.epochs:
                print(
                    f"run={run + 1}/{args.runs} epoch={epoch}/{args.epochs} "
                    f"loss={float(loss.detach()):.4f} train={100 * scores[0]:.2f} "
                    f"valid={100 * scores[1]:.2f} test={100 * scores[2]:.2f} "
                    f"best_valid={100 * best_validation:.2f}",
                    flush=True,
                )
        if best_state is None:
            raise RuntimeError("no validation checkpoint was selected")
        model.load_state_dict(best_state)
        restored = evaluate(
            model,
            features,
            edge_index,
            labels,
            split,
            args.metric,
        )
        selected = logger.best_result(run)
        if abs(restored[1] - float(selected["valid"])) > 1e-7:
            raise RuntimeError("restored validation differs from selected checkpoint")
        if abs(restored[2] - float(selected["test"])) > 1e-7:
            raise RuntimeError("restored test differs from selected checkpoint")
        logger.finish_run(run, model.method_diagnostics())
        logger.print_statistics(run)

    logger.print_statistics()
    variant = "dpcgcn-s" if args.sgef else "dpcgcn"
    logger.save(args.output_dir / variant / args.dataset, run_configuration, args.metric)


if __name__ == "__main__":
    main()
