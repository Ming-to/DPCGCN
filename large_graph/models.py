from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

from dpcgcn import DPCOperator


class ProductsDPCGCN(nn.Module):
    """DPC-GCN in the pre-normalized ogbn-products backbone."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        *,
        num_layers: int,
        dropout: float,
        alpha0: float,
        lambda0: float = 0.0,
        use_sgef: bool = False,
    ) -> None:
        super().__init__()
        self.dropout = float(dropout)
        self.input_linear = nn.Linear(in_channels, hidden_channels)
        self.classifier = nn.Linear(hidden_channels, out_channels)
        self.output_norm = nn.LayerNorm(hidden_channels)
        self.layer_norms = nn.ModuleList()
        self.convolutions = nn.ModuleList()
        for _ in range(num_layers):
            self.layer_norms.append(nn.LayerNorm(hidden_channels))
            self.convolutions.append(
                GCNConv(hidden_channels, hidden_channels, cached=False, normalize=True)
            )
        self.taus = nn.ParameterList(
            [nn.Parameter(torch.zeros(1)) for _ in range(num_layers)] if use_sgef else []
        )
        self.operator = DPCOperator(
            num_layers,
            alpha0=alpha0,
            lambda0=lambda0,
        )

    def reset_parameters(self) -> None:
        self.input_linear.reset_parameters()
        self.classifier.reset_parameters()
        self.output_norm.reset_parameters()
        for normalization, convolution in zip(
            self.layer_norms,
            self.convolutions,
            strict=True,
        ):
            normalization.reset_parameters()
            convolution.reset_parameters()
        self.operator.reset_parameters()
        with torch.no_grad():
            for tau in self.taus:
                tau.zero_()

    def alpha_parameters(self):
        return self.operator.alpha_parameters()

    def flow_parameters(self):
        return tuple(self.taus)

    def project_alphas_(self) -> None:
        self.operator.project_alphas_()

    def clear_graph_cache(self) -> None:
        self.operator.clear_cache()

    def method_diagnostics(self):
        values = self.operator.diagnostics()
        if self.taus:
            values['tau'] = [float(torch.tanh(t).detach().cpu()) for t in self.taus]
        return values

    def forward(
        self,
        features: torch.Tensor,
        edge_index: torch.Tensor,
        full_degree: torch.Tensor | None = None,
        full_topology_t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.operator.set_external_topology(full_degree, full_topology_t)
        try:
            hidden = self.input_linear(features)
            for layer_index, (normalization, convolution) in enumerate(
                zip(self.layer_norms, self.convolutions, strict=True)
            ):
                normalized = F.relu(normalization(hidden))
                normalized = F.dropout(
                    normalized,
                    p=self.dropout,
                    training=self.training,
                )
                hidden = self.operator(
                    normalized,
                    edge_index,
                    convolution,
                    layer_index,
                )
                if self.taus:
                    propagated = self.operator.propagate_gcn(hidden, edge_index)
                    hidden = hidden + torch.tanh(self.taus[layer_index]) * (propagated - hidden)
            hidden = F.relu(self.output_norm(hidden))
            hidden = F.dropout(hidden, p=self.dropout, training=self.training)
            return self.classifier(hidden)
        finally:
            self.operator.clear_external_topology()
