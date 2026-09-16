from __future__ import annotations

from argparse import ArgumentParser, Namespace
from pathlib import Path

import torch


GRAPH_ROOT = Path(__file__).resolve().parent


def parser_add_main_args(parser: ArgumentParser) -> None:
    parser.add_argument("--dataset", type=str, default="ogbn-arxiv")
    parser.add_argument("--data_dir", type=Path, default=GRAPH_ROOT / "data")
    parser.add_argument("--output_dir", type=Path, default=GRAPH_ROOT / "results")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--runs", type=int, default=3)

    parser.add_argument("--hidden_channels", type=int, default=256)
    parser.add_argument("--local_layers", type=int, default=4)
    parser.add_argument("--res", action="store_true")
    parser.add_argument("--ln", action="store_true")
    parser.add_argument("--bn", action="store_true")

    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--in_dropout", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--alpha0", type=float, default=0.0)
    parser.add_argument("--lambda0", type=float, default=0.0)
    parser.add_argument("--m_tau", type=float, default=1.0)
    parser.add_argument("--sgef", action="store_true")

    parser.add_argument("--batch_size", type=int, default=550000)
    parser.add_argument("--train_num_parts", type=int, default=10)
    parser.add_argument("--num_workers", type=int, default=5)
    parser.add_argument("--display_step", type=int, default=50)
    parser.add_argument("--eval_step", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")


def parse_method(
    args: Namespace,
    in_channels: int,
    out_channels: int,
    device: torch.device,
):
    from dpcgcn import DPCGCN, DPCGCNS
    from models import ProductsDPCGCN

    if args.dataset == "ogbn-products":
        return ProductsDPCGCN(
            in_channels,
            args.hidden_channels,
            out_channels,
            num_layers=args.local_layers,
            dropout=args.dropout,
            alpha0=args.alpha0,
            lambda0=args.lambda0,
            use_sgef=args.sgef,
        ).to(device)
    model_class = DPCGCNS if args.sgef else DPCGCN
    return model_class(
        in_channels,
        args.hidden_channels,
        out_channels,
        num_layers=args.local_layers,
        dropout=args.dropout,
        input_dropout=args.in_dropout,
        alpha0=args.alpha0,
        lambda0=args.lambda0,
        residual=args.res,
        layer_norm=args.ln,
        batch_norm=args.bn,
    ).to(device)
