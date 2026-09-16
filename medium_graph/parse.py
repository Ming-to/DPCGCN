from __future__ import annotations

from argparse import ArgumentParser, Namespace
from pathlib import Path

import torch


GRAPH_ROOT = Path(__file__).resolve().parent


def parser_add_main_args(parser: ArgumentParser) -> None:
    parser.add_argument("--dataset", type=str, default="cora")
    parser.add_argument("--data_dir", type=Path, default=GRAPH_ROOT / "data")
    parser.add_argument("--output_dir", type=Path, default=GRAPH_ROOT / "results")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--metric", choices=("acc", "rocauc"), default=None)

    parser.add_argument("--hidden_channels", type=int, default=256)
    parser.add_argument("--local_layers", type=int, default=2)
    parser.add_argument("--pre_linear", action="store_true")
    parser.add_argument("--res", action="store_true")
    parser.add_argument("--ln", action="store_true")
    parser.add_argument("--bn", action="store_true")

    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--alpha0", type=float, default=0.0)
    parser.add_argument("--lambda0", type=float, default=0.0)
    parser.add_argument("--m_tau", type=float, default=1.0)
    parser.add_argument("--sgef", action="store_true")

    parser.add_argument("--display_step", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true")


def parse_method(
    args: Namespace,
    in_channels: int,
    out_channels: int,
    device: torch.device,
):
    from initialization import build_paper_model

    return build_paper_model(args, in_channels, out_channels, device)
