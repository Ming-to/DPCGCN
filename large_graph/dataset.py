from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import numpy as np
import scipy.io
import torch
from ogb.nodeproppred import PygNodePropPredDataset
from torch_geometric.data import Data
from torch_geometric.utils import add_self_loops, remove_self_loops, to_undirected


@contextmanager
def compatible_torch_load():
    original = torch.load

    def load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original(*args, **kwargs)

    torch.load = load
    try:
        yield
    finally:
        torch.load = original


def load_large_graph(
    data_root: Path,
    dataset: str,
    runs: int,
) -> tuple[Data, list[dict[str, torch.Tensor]]]:
    if dataset in {"ogbn-arxiv", "ogbn-products"}:
        with compatible_torch_load():
            source = PygNodePropPredDataset(dataset, root=str(data_root / "ogb"))
        graph = source[0]
        graph.x = graph.x.float().contiguous()
        graph.y = graph.y.view(-1).long().contiguous()
        split = {
            name: index.view(-1).long().contiguous()
            for name, index in source.get_idx_split().items()
        }
        edge_index = graph.edge_index.long()
        if dataset == "ogbn-arxiv":
            edge_index = to_undirected(edge_index, num_nodes=graph.num_nodes)
            edge_index, _ = remove_self_loops(edge_index)
        edge_index, _ = add_self_loops(edge_index, num_nodes=graph.num_nodes)
        graph.edge_index = edge_index.contiguous()
        return graph, [split for _ in range(runs)]
    if dataset == "pokec":
        payload = scipy.io.loadmat(data_root / "pokec" / "pokec.mat")
        graph = Data(
            x=torch.tensor(payload["node_feat"]).float(),
            y=torch.tensor(payload["label"].reshape(-1)).long(),
            edge_index=torch.tensor(payload["edge_index"]).long(),
        )
        graph.edge_index = to_undirected(graph.edge_index, num_nodes=graph.num_nodes)
        graph.edge_index, _ = remove_self_loops(graph.edge_index)
        graph.edge_index, _ = add_self_loops(graph.edge_index, num_nodes=graph.num_nodes)
        split_payload = np.load(
            Path(__file__).resolve().parent / "splits" / "pokec-splits.npy",
            allow_pickle=True,
        )
        if runs > len(split_payload):
            raise ValueError(f"Pokec provides only {len(split_payload)} splits")
        splits = [
            {
                name: torch.from_numpy(np.asarray(split_payload[run][name])).long()
                for name in ("train", "valid", "test")
            }
            for run in range(runs)
        ]
        return graph, splits
    raise ValueError(f"unsupported large dataset: {dataset}")
