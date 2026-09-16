"""Initialize the paper's continuous RNG stream without extra model branches."""

from __future__ import annotations

import math
from argparse import Namespace

import torch

from dpcgcn import DPCGCN, DPCGCNS


@torch.no_grad()
def _linear(in_features, out_features, device, target=None):
    """Draw one PyTorch Linear initialization, retaining it only if used."""
    weight = torch.empty(out_features, in_features, device=device)
    torch.nn.init.kaiming_uniform_(weight, a=math.sqrt(5))
    bias = torch.empty(out_features, device=device)
    bound = 1 / math.sqrt(in_features)
    torch.nn.init.uniform_(bias, -bound, bound)
    if target is not None:
        target.weight.copy_(weight)
        target.bias.copy_(bias)


@torch.no_grad()
def _convolution(in_features, out_features, device, target=None, *, constructor=False):
    """GCNConv draws Glorot weights twice at construction, once on reset."""
    weight = torch.empty(out_features, in_features, device=device)
    bound = math.sqrt(6.0 / (in_features + out_features))
    if constructor:
        weight.uniform_(-bound, bound)
    weight.uniform_(-bound, bound)
    if target is not None:
        target.lin.weight.copy_(weight)
        target.bias.zero_()


def build_paper_model(args: Namespace, in_channels: int, out_channels: int,
                      device: torch.device) -> DPCGCN:
    # Construct only active layers; replay the paper's initialization draws below.
    with torch.random.fork_rng(devices=[]):
        model_class = DPCGCNS if args.sgef else DPCGCN
        model = model_class(
            in_channels, args.hidden_channels, out_channels,
            num_layers=args.local_layers, dropout=args.dropout,
            alpha0=args.alpha0, lambda0=args.lambda0,
            pre_linear=args.pre_linear, residual=args.res,
            layer_norm=args.ln, batch_norm=args.bn,
        )
    hidden = args.hidden_channels
    layer_input = hidden if args.pre_linear else in_channels
    _linear(in_channels, hidden, "cpu", model.input_linear)
    for index, convolution in enumerate(model.convolutions):
        _convolution(layer_input, hidden, "cpu", convolution, constructor=True)
        residual = None if model.residuals is None else model.residuals[index]
        _linear(layer_input, hidden, "cpu", residual)
        # Advance the original backbone RNG positions without registering layers.
        _convolution(hidden, hidden, "cpu", constructor=True)
        _linear(4, 1, "cpu")
        layer_input = hidden
    _linear(hidden, out_channels, "cpu", model.classifier)
    for _ in model.convolutions:
        _linear(4, 1, "cpu")
    return model.to(device)


@torch.no_grad()
def reset_paper_stream(model: DPCGCN) -> None:
    """Reset active parameters while preserving the original draw order."""
    device = next(model.parameters()).device
    hidden = model.classifier.in_features
    in_channels = (
        model.input_linear.in_features if model.input_linear is not None
        else model.convolutions[0].in_channels
    )
    for convolution in model.convolutions:
        _convolution(convolution.in_channels, hidden, device, convolution)
    for index, convolution in enumerate(model.convolutions):
        residual = None if model.residuals is None else model.residuals[index]
        _linear(convolution.in_channels, hidden, device, residual)
    for normalization in model.normalizations:
        normalization.reset_parameters()
    _linear(in_channels, hidden, device, model.input_linear)
    _linear(hidden, model.classifier.out_features, device, model.classifier)
    for _ in model.convolutions:
        _convolution(hidden, hidden, device)
    for _ in model.convolutions:
        _linear(4, 1, device)
    model.operator.reset_parameters()
    for tau in model.flow_parameters():
        tau.zero_()
