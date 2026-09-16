#!/usr/bin/env python3
"""Train current-formula DPC-GCN on one large-graph dataset."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import RandomNodeLoader
from torch_geometric.utils import index_to_mask, subgraph


RELEASE_ROOT = Path(__file__).resolve().parents[1]
if str(RELEASE_ROOT) not in sys.path:
    sys.path.insert(0, str(RELEASE_ROOT))

from dpcgcn import precompute_topology
from dataset import load_large_graph
from eval import evaluate
from logger import Logger
from parse import parse_method, parser_add_main_args


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser_add_main_args(parser)
    args = parser.parse_args()
    if args.dataset not in {"ogbn-arxiv", "ogbn-products", "pokec"}:
        parser.error(f"unsupported dataset: {args.dataset}")
    if args.runs < 1 or args.runs > 3 or args.epochs < 1:
        parser.error("runs must be between 1 and 3; epochs must be positive")
    if args.num_workers < 0 or args.train_num_parts < 1:
        parser.error("num_workers must be non-negative and train_num_parts positive")
    if args.seed != 42:
        parser.error("large graphs use seeds 42, 43, and 44 (base seed 42)")
    if args.eval_step < 1 or args.display_step < 1 or args.batch_size < 1 or args.m_tau <= 0:
        parser.error("eval_step, display_step, batch_size and m_tau must be positive")
    if args.ln and args.bn:
        parser.error("--ln and --bn are mutually exclusive")
    return args


def fix_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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


def clone_state(model) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }


def train_full(
    model,
    optimizer,
    graph: Data,
    split: dict[str, torch.Tensor],
    epochs: int,
    display_step: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], int, float, float]:
    model.to(device)
    features = graph.x.to(device)
    edge_index = graph.edge_index.to(device)
    labels = graph.y.to(device)
    indices = {name: value.to(device) for name, value in split.items()}
    best_validation = float("-inf")
    best_test = float("nan")
    best_epoch = -1
    best_state = None
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(features, edge_index)
        loss = F.cross_entropy(logits[indices["train"]], labels[indices["train"]])
        loss.backward()
        optimizer.step()
        model.project_alphas_()
        scores = evaluate(model, graph, split, None, None, device, use_cpu=False)
        if scores[1] > best_validation:
            best_validation = scores[1]
            best_test = scores[2]
            best_epoch = epoch
            best_state = clone_state(model)
        if epoch == 0 or epoch % display_step == 0 or epoch + 1 == epochs:
            print(
                f"epoch={epoch:04d} loss={float(loss.detach()):.4f} "
                f"train={100 * scores[0]:.2f} valid={100 * scores[1]:.2f} "
                f"test={100 * scores[2]:.2f} best_valid={100 * best_validation:.2f}",
                flush=True,
            )
    if best_state is None:
        raise RuntimeError("no validation checkpoint was selected")
    return best_state, best_epoch, best_validation, best_test


def train_pokec(
    model,
    optimizer,
    graph: Data,
    split: dict[str, torch.Tensor],
    full_degree: torch.Tensor,
    full_topology_t: torch.Tensor,
    epochs: int,
    batch_size: int,
    eval_step: int,
    display_step: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], int, float, float]:
    train_mask = torch.zeros(graph.num_nodes, dtype=torch.bool)
    train_mask[split["train"]] = True
    best_validation = float("-inf")
    best_test = float("nan")
    best_epoch = -1
    best_state = None
    num_batches = graph.num_nodes // batch_size + 1
    for epoch in range(epochs):
        model.to(device)
        model.train()
        permutation = torch.randperm(graph.num_nodes)
        total_loss = 0.0
        trained_batches = 0
        for batch_index in range(num_batches):
            node_index = permutation[batch_index * batch_size : (batch_index + 1) * batch_size]
            if node_index.numel() == 0:
                continue
            batch_train_mask = train_mask[node_index]
            if not bool(batch_train_mask.any()):
                continue
            batch_edges, _ = subgraph(
                node_index,
                graph.edge_index,
                relabel_nodes=True,
                num_nodes=graph.num_nodes,
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(
                graph.x[node_index].to(device),
                batch_edges.to(device),
                full_degree[node_index].to(device),
                full_topology_t[node_index].to(device),
            )
            loss = F.cross_entropy(
                logits[batch_train_mask.to(device)],
                graph.y[node_index][batch_train_mask].to(device),
            )
            loss.backward()
            optimizer.step()
            model.project_alphas_()
            total_loss += float(loss.detach().cpu())
            trained_batches += 1
        if trained_batches == 0:
            raise RuntimeError("no train-bearing Pokec batch")
        if epoch % eval_step == 0:
            scores = evaluate(
                model,
                graph,
                split,
                full_degree,
                full_topology_t,
                device,
                use_cpu=True,
            )
            if scores[1] > best_validation:
                best_validation = scores[1]
                best_test = scores[2]
                best_epoch = epoch
                best_state = clone_state(model)
            if epoch == 0 or epoch % display_step == 0 or epoch + 1 == epochs:
                print(
                    f"epoch={epoch:04d} loss={total_loss / trained_batches:.4f} "
                    f"train={100 * scores[0]:.2f} valid={100 * scores[1]:.2f} "
                    f"test={100 * scores[2]:.2f} best_valid={100 * best_validation:.2f}",
                    flush=True,
                )
    if best_state is None:
        raise RuntimeError("no validation checkpoint was selected")
    return best_state, best_epoch, best_validation, best_test


def products_data(
    graph: Data,
    split: dict[str, torch.Tensor],
    full_degree: torch.Tensor,
    full_topology_t: torch.Tensor,
) -> Data:
    data = Data(
        x=graph.x,
        edge_index=graph.edge_index,
        y=graph.y,
        full_degree=full_degree,
        full_topology_t=full_topology_t,
    )
    for name in ("train", "valid", "test"):
        data[f"{name}_mask"] = index_to_mask(split[name], graph.num_nodes)
    return data


def train_products(
    model,
    optimizer,
    graph: Data,
    split: dict[str, torch.Tensor],
    full_degree: torch.Tensor,
    full_topology_t: torch.Tensor,
    epochs: int,
    train_parts: int,
    num_workers: int,
    display_step: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], int, float, float]:
    loader = RandomNodeLoader(
        products_data(graph, split, full_degree, full_topology_t),
        num_parts=train_parts,
        shuffle=True,
        num_workers=num_workers,
    )
    best_validation = float("-inf")
    best_test = float("nan")
    best_epoch = -1
    best_state = None
    for epoch in range(1, epochs + 1):
        model.to(device)
        model.train()
        total_loss = 0.0
        total_examples = 0
        for batch in loader:
            batch = batch.to(device)
            if not bool(batch.train_mask.any()):
                continue
            optimizer.zero_grad(set_to_none=True)
            logits = model(
                batch.x,
                batch.edge_index,
                batch.full_degree,
                batch.full_topology_t,
            )
            loss = F.cross_entropy(
                logits[batch.train_mask],
                batch.y[batch.train_mask],
            )
            loss.backward()
            optimizer.step()
            model.project_alphas_()
            examples = int(batch.train_mask.sum())
            total_loss += float(loss.detach().cpu()) * examples
            total_examples += examples
        if total_examples == 0:
            raise RuntimeError("no train-bearing Products batch")
        scores = evaluate(
            model,
            graph,
            split,
            full_degree,
            full_topology_t,
            device,
            use_cpu=False,
        )
        if scores[1] > best_validation:
            best_validation = scores[1]
            best_test = scores[2]
            best_epoch = epoch
            best_state = clone_state(model)
        if epoch == 1 or epoch % display_step == 0 or epoch == epochs:
            print(
                f"epoch={epoch:04d} loss={total_loss / total_examples:.4f} "
                f"train={100 * scores[0]:.2f} valid={100 * scores[1]:.2f} "
                f"test={100 * scores[2]:.2f} best_valid={100 * best_validation:.2f}",
                flush=True,
            )
    if best_state is None:
        raise RuntimeError("no validation checkpoint was selected")
    return best_state, best_epoch, best_validation, best_test


def main() -> None:
    args = parse_args()
    configuration = {
        "dataset": args.dataset,
        "runs": args.runs,
        "hidden_channels": args.hidden_channels,
        "local_layers": args.local_layers,
        "dropout": args.dropout,
        "in_dropout": args.in_dropout,
        "epochs": args.epochs,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "alpha0": args.alpha0,
        "lambda0": args.lambda0,
        "m_tau": args.m_tau if args.sgef else None,
        "sgef": args.sgef,
        "residual": args.res,
        "layer_norm": args.ln,
        "batch_norm": args.bn,
        "batch_size": args.batch_size,
        "train_num_parts": args.train_num_parts,
        "eval_step": args.eval_step,
        "seed": args.seed,
        "seed_policy": "independent_42_43_44",
        "run_seeds": list(range(args.seed, args.seed + args.runs)),
        "conda_environment": os.environ.get("CONDA_DEFAULT_ENV"),
        "python_executable": sys.executable,
        "alpha_parameterization": "direct_projected_[0,1]",
        "lambda_parameterization": "tanh",
    }
    print(json.dumps(configuration, indent=2), flush=True)
    if args.dry_run:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("large-graph experiments require CUDA")
    device = torch.device(f"cuda:{args.device}")
    graph, splits = load_large_graph(args.data_dir, args.dataset, args.runs)
    full_degree = None
    full_topology_t = None
    if args.dataset in {"ogbn-products", "pokec"}:
        full_degree, full_topology_t = precompute_topology(
            graph.edge_index,
            graph.num_nodes,
        )
    logger = Logger(args.runs)
    for run in range(args.runs):
        fix_seed(args.seed + run)
        model = parse_method(args, graph.x.size(1), int(graph.y.max()) + 1, device)
        model.reset_parameters()
        optimizer = optimizer_for(model, args.lr, args.weight_decay, args.m_tau)
        started = time.time()
        if args.dataset == "ogbn-arxiv":
            result = train_full(
                model,
                optimizer,
                graph,
                splits[run],
                args.epochs,
                args.display_step,
                device,
            )
        elif args.dataset == "pokec":
            result = train_pokec(
                model,
                optimizer,
                graph,
                splits[run],
                full_degree,
                full_topology_t,
                args.epochs,
                args.batch_size,
                args.eval_step,
                args.display_step,
                device,
            )
        else:
            result = train_products(
                model,
                optimizer,
                graph,
                splits[run],
                full_degree,
                full_topology_t,
                args.epochs,
                args.train_num_parts,
                args.num_workers,
                args.display_step,
                device,
            )
        best_state, best_epoch, best_validation, observed_test = result
        model.load_state_dict(best_state)
        final_scores = evaluate(
            model,
            graph,
            splits[run],
            full_degree,
            full_topology_t,
            device,
            use_cpu=args.dataset == "pokec",
        )
        if abs(final_scores[1] - best_validation) > 1e-7:
            raise RuntimeError("restored validation differs from selected checkpoint")
        if abs(final_scores[2] - observed_test) > 1e-7:
            raise RuntimeError("restored test differs from selected checkpoint")
        logger.add_result(
            run,
            best_epoch,
            final_scores[1],
            final_scores[2],
            time.time() - started,
            model.method_diagnostics(),
        )
        logger.print_statistics(run)
        del model, optimizer, best_state, result
    logger.print_statistics()
    variant = "dpcgcn-s" if args.sgef else "dpcgcn"
    logger.save(args.output_dir / variant / args.dataset, configuration)


if __name__ == "__main__":
    main()
