"""Submission implementation of DPC-GCN and DPC-GCN-S."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_sparse import SparseTensor


@torch.no_grad()
def precompute_topology(
    edge_index: torch.Tensor,
    num_nodes: int,
    *,
    dtype: torch.dtype = torch.float32,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute full-graph degree and the centered topology coordinate."""

    normalized_edges, normalized_weights = gcn_norm(
        edge_index.detach().cpu().long(),
        edge_weight=None,
        num_nodes=num_nodes,
        add_self_loops=True,
        dtype=dtype,
    )
    source, destination = normalized_edges
    degree = torch.bincount(destination, minlength=num_nodes).to(dtype=dtype)
    safe_degree = degree.clamp_min(1.0)
    kappa = (safe_degree[source] / safe_degree[destination]).sqrt() - 1.0
    delta_weights = normalized_weights * kappa
    gcn_energy = torch.zeros(num_nodes, dtype=dtype)
    delta_energy = torch.zeros_like(gcn_energy)
    gcn_energy.index_add_(0, destination, normalized_weights.square())
    delta_energy.index_add_(0, destination, delta_weights.square())
    discrepancy = delta_energy.sqrt() / (gcn_energy.sqrt() + eps)
    score = discrepancy / (1.0 + discrepancy)
    total_energy = delta_energy.sum()
    if float(total_energy) <= eps:
        return degree, torch.zeros_like(score)
    centered = score - (delta_energy * score).sum() / total_energy
    scale = centered.abs().max()
    coordinate = (
        centered / scale if float(scale) > eps else torch.zeros_like(centered)
    )
    return degree, coordinate


class DPCOperator(nn.Module):
    """Degree-potential operator calibration for a sequence of GCN layers."""

    def __init__(
        self,
        num_layers: int,
        *,
        alpha0: float,
        lambda0: float,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be positive")
        if not 0.0 <= alpha0 <= 1.0:
            raise ValueError("alpha0 must be in [0, 1]")
        if not -1.0 < lambda0 < 1.0:
            raise ValueError("lambda0 must lie strictly inside (-1, 1)")
        self.alpha0 = float(alpha0)
        self.lambda0 = float(lambda0)
        self.lambda_raw_init = math.atanh(self.lambda0)
        self.eps = float(eps)
        self.alphas = nn.ParameterList(
            nn.Parameter(torch.full((1,), self.alpha0))
            for _ in range(num_layers)
        )
        self.lambdas = nn.ParameterList(
            nn.Parameter(torch.full((1,), self.lambda_raw_init))
            for _ in range(num_layers)
        )
        self._signature: tuple[Any, ...] | None = None
        self._adjacency: SparseTensor | None = None
        self._row: torch.Tensor | None = None
        self._column: torch.Tensor | None = None
        self._gcn_weight: torch.Tensor | None = None
        self._kappa: torch.Tensor | None = None
        self._coordinate: torch.Tensor | None = None
        self._external_degree: torch.Tensor | None = None
        self._external_coordinate: torch.Tensor | None = None

    def reset_parameters(self) -> None:
        with torch.no_grad():
            for alpha in self.alphas:
                alpha.fill_(self.alpha0)
            for slope in self.lambdas:
                slope.fill_(self.lambda_raw_init)
        self.clear_cache()

    def clear_cache(self) -> None:
        self._signature = None
        self._adjacency = None
        self._row = None
        self._column = None
        self._gcn_weight = None
        self._kappa = None
        self._coordinate = None

    def alpha_parameters(self) -> tuple[nn.Parameter, ...]:
        return tuple(self.alphas)

    def project_alphas_(self) -> None:
        with torch.no_grad():
            for alpha in self.alphas:
                alpha.clamp_(0.0, 1.0)

    def set_external_topology(
        self,
        degree: torch.Tensor | None,
        coordinate: torch.Tensor | None,
    ) -> None:
        if (degree is None) != (coordinate is None):
            raise ValueError("degree and coordinate must be supplied together")
        self._external_degree = degree
        self._external_coordinate = coordinate
        self.clear_cache()

    def clear_external_topology(self) -> None:
        self._external_degree = None
        self._external_coordinate = None
        self.clear_cache()

    def _build_components(
        self,
        features: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> None:
        degree = self._external_degree
        coordinate = self._external_coordinate
        signature = (
            edge_index.data_ptr(),
            edge_index.device,
            edge_index.size(1),
            features.device,
            features.dtype,
            features.size(0),
            None if degree is None else degree.data_ptr(),
            None if coordinate is None else coordinate.data_ptr(),
        )
        if signature == self._signature:
            return
        num_nodes = features.size(0)
        normalized_edges, normalized_weights = gcn_norm(
            edge_index,
            edge_weight=None,
            num_nodes=num_nodes,
            add_self_loops=True,
            dtype=features.dtype,
        )
        source, destination = normalized_edges
        adjacency = SparseTensor(
            row=destination,
            col=source,
            value=normalized_weights,
            sparse_sizes=(num_nodes, num_nodes),
        ).coalesce()
        row, column, gcn_weight = adjacency.coo()
        if gcn_weight is None:
            raise RuntimeError("normalized adjacency has no weights")
        if degree is None:
            safe_degree = torch.bincount(
                destination, minlength=num_nodes
            ).to(device=features.device, dtype=features.dtype).clamp_min(1.0)
        else:
            safe_degree = degree.to(
                device=features.device, dtype=features.dtype
            ).clamp_min(1.0)
        kappa = (safe_degree[column] / safe_degree[row]).sqrt() - 1.0
        if coordinate is None:
            delta_weight = gcn_weight * kappa
            gcn_energy = torch.zeros(
                num_nodes, device=row.device, dtype=features.dtype
            )
            delta_energy = torch.zeros_like(gcn_energy)
            gcn_energy.index_add_(0, row, gcn_weight.square())
            delta_energy.index_add_(0, row, delta_weight.square())
            discrepancy = delta_energy.sqrt() / (gcn_energy.sqrt() + self.eps)
            score = discrepancy / (1.0 + discrepancy)
            total_energy = delta_energy.sum()
            if float(total_energy.detach().cpu()) > self.eps:
                centered = score - (delta_energy * score).sum() / total_energy
                scale = centered.abs().max()
                topology_coordinate = (
                    centered / scale
                    if float(scale.detach().cpu()) > self.eps
                    else torch.zeros_like(centered)
                )
            else:
                topology_coordinate = torch.zeros_like(score)
        else:
            topology_coordinate = coordinate.to(
                device=features.device, dtype=features.dtype
            )
        self._signature = signature
        self._adjacency = adjacency
        self._row = row
        self._column = column
        self._gcn_weight = gcn_weight
        self._kappa = kappa
        self._coordinate = topology_coordinate

    def _components(
        self,
    ) -> tuple[
        SparseTensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        values = (
            self._adjacency,
            self._row,
            self._column,
            self._gcn_weight,
            self._kappa,
            self._coordinate,
        )
        if any(value is None for value in values):
            raise RuntimeError("graph components are unavailable")
        return values  # type: ignore[return-value]

    def forward(
        self,
        features: torch.Tensor,
        edge_index: torch.Tensor,
        convolution: GCNConv,
        layer_index: int,
    ) -> torch.Tensor:
        self._build_components(features, edge_index)
        _, row, column, gcn_weight, kappa, coordinate = self._components()
        alpha = self.alphas[layer_index].squeeze(0)
        slope = torch.tanh(self.lambdas[layer_index]).squeeze(0)
        coefficient = alpha + slope * coordinate
        mixed_weight = gcn_weight * (1.0 + coefficient[row] * kappa)
        mixed_adjacency = SparseTensor(
            row=row,
            col=column,
            value=mixed_weight,
            sparse_sizes=(features.size(0), features.size(0)),
            is_sorted=True,
            trust_data=True,
        )
        output = mixed_adjacency.matmul(convolution.lin(features))
        if convolution.bias is not None:
            output = output + convolution.bias
        return output

    def propagate_gcn(
        self,
        state: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        self._build_components(state, edge_index)
        adjacency, *_ = self._components()
        return adjacency.matmul(state)

    def diagnostics(self) -> dict[str, list[float]]:
        return {
            "alpha": [float(value.detach().cpu()) for value in self.alphas],
            "lambda": [
                float(torch.tanh(value).detach().cpu())
                for value in self.lambdas
            ],
        }


class DPCGCN(nn.Module):
    """DPC-GCN: a GCN backbone whose propagation layers use DPC."""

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
        input_dropout: float = 0.0,
        pre_linear: bool = False,
        residual: bool = False,
        layer_norm: bool = False,
        batch_norm: bool = False,
    ) -> None:
        super().__init__()
        if layer_norm and batch_norm:
            raise ValueError("layer_norm and batch_norm are mutually exclusive")
        self.dropout = float(dropout)
        self.input_dropout = float(input_dropout)
        self.pre_linear = bool(pre_linear)
        self.use_residual = bool(residual)
        self.use_layer_norm = bool(layer_norm)
        self.use_batch_norm = bool(batch_norm)
        self.input_linear = (
            nn.Linear(in_channels, hidden_channels) if self.pre_linear else None
        )
        layer_input = hidden_channels if self.pre_linear else in_channels
        self.convolutions = nn.ModuleList()
        self.residuals = nn.ModuleList() if self.use_residual else None
        self.normalizations = nn.ModuleList()
        for _ in range(num_layers):
            self.convolutions.append(
                GCNConv(layer_input, hidden_channels, cached=False, normalize=True)
            )
            if self.residuals is not None:
                self.residuals.append(nn.Linear(layer_input, hidden_channels))
            if self.use_layer_norm:
                self.normalizations.append(nn.LayerNorm(hidden_channels))
            elif self.use_batch_norm:
                self.normalizations.append(nn.BatchNorm1d(hidden_channels))
            layer_input = hidden_channels
        self.classifier = nn.Linear(hidden_channels, out_channels)
        self.operator = DPCOperator(
            num_layers,
            alpha0=alpha0,
            lambda0=lambda0,
        )

    def reset_parameters(self) -> None:
        if self.input_linear is not None:
            self.input_linear.reset_parameters()
        for convolution in self.convolutions:
            convolution.reset_parameters()
        if self.residuals is not None:
            for residual in self.residuals:
                residual.reset_parameters()
        for normalization in self.normalizations:
            normalization.reset_parameters()
        self.classifier.reset_parameters()
        self.operator.reset_parameters()

    def alpha_parameters(self) -> tuple[nn.Parameter, ...]:
        return self.operator.alpha_parameters()

    def flow_parameters(self) -> tuple[nn.Parameter, ...]:
        return ()

    def project_alphas_(self) -> None:
        self.operator.project_alphas_()

    def clear_graph_cache(self) -> None:
        self.operator.clear_cache()

    def method_diagnostics(self) -> dict[str, list[float]]:
        return self.operator.diagnostics()

    def _apply_flow(
        self,
        state: torch.Tensor,
        edge_index: torch.Tensor,
        layer_index: int,
    ) -> torch.Tensor:
        del edge_index, layer_index
        return state

    def forward(
        self,
        features: torch.Tensor,
        edge_index: torch.Tensor,
        full_degree: torch.Tensor | None = None,
        full_topology_t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        uses_external_topology = full_degree is not None or full_topology_t is not None
        if uses_external_topology:
            self.operator.set_external_topology(full_degree, full_topology_t)
        try:
            hidden_features = F.dropout(
                features,
                p=self.input_dropout,
                training=self.training,
            )
            if self.input_linear is not None:
                hidden_features = self.input_linear(hidden_features)
                hidden_features = F.dropout(
                    hidden_features,
                    p=self.dropout,
                    training=self.training,
                )
            for layer_index, convolution in enumerate(self.convolutions):
                layer_input = hidden_features
                state = self.operator(
                    layer_input,
                    edge_index,
                    convolution,
                    layer_index,
                )
                if self.residuals is not None:
                    state = state + self.residuals[layer_index](layer_input)
                state = self._apply_flow(state, edge_index, layer_index)
                if self.normalizations:
                    state = self.normalizations[layer_index](state)
                hidden_features = F.relu(state)
                hidden_features = F.dropout(
                    hidden_features,
                    p=self.dropout,
                    training=self.training,
                )
            return self.classifier(hidden_features)
        finally:
            if uses_external_topology:
                self.operator.clear_external_topology()


class DPCGCNS(DPCGCN):
    """DPC-GCN-S: DPC-GCN followed by signed graph-energy flow per layer."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.taus = nn.ParameterList(
            nn.Parameter(torch.zeros(1))
            for _ in range(len(self.convolutions))
        )

    def reset_parameters(self) -> None:
        super().reset_parameters()
        if hasattr(self, "taus"):
            with torch.no_grad():
                for tau in self.taus:
                    tau.zero_()

    def flow_parameters(self) -> tuple[nn.Parameter, ...]:
        return tuple(self.taus)

    def _apply_flow(
        self,
        state: torch.Tensor,
        edge_index: torch.Tensor,
        layer_index: int,
    ) -> torch.Tensor:
        propagated = self.operator.propagate_gcn(state, edge_index)
        tau = torch.tanh(self.taus[layer_index]).squeeze(0)
        return state + tau * (propagated - state)

    def method_diagnostics(self) -> dict[str, list[float]]:
        diagnostics = super().method_diagnostics()
        diagnostics["tau"] = [
            float(torch.tanh(value).detach().cpu()) for value in self.taus
        ]
        return diagnostics
