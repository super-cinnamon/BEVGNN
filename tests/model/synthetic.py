"""Tiny synthetic graphs following the spec §13.4 Data contract, for model / training tests."""
import torch
from torch_geometric.data import Data

T_HIST, F_NODE, EDGE_DIM = 5, 12, 13


def make_graph(num_nodes: int = 4, seed: int = 0, risky: bool = True) -> Data:
    """Fully connected directed graph; node 0 is the ego; pair label 1 on edge 1 -> ego if risky."""
    gen = torch.Generator().manual_seed(seed)
    senders, receivers = zip(*[(j, i) for i in range(num_nodes) for j in range(num_nodes) if i != j])
    edge_index = torch.tensor([senders, receivers])
    y_pair = ((edge_index[0] == 1) & (edge_index[1] == 0) & risky).float()
    is_ego = torch.zeros(num_nodes, dtype=torch.bool)
    is_ego[0] = True
    return Data(
        x_hist=torch.randn(num_nodes, T_HIST, F_NODE, generator=gen),
        pos=torch.randn(num_nodes, 2, generator=gen) * 10, vel=torch.randn(num_nodes, 2, generator=gen),
        heading=torch.rand(num_nodes, generator=gen) * 6.28, conf=torch.rand(num_nodes, generator=gen),
        is_ego=is_ego, ego_idx=0, edge_index=edge_index,
        edge_attr=torch.randn(edge_index.shape[1], EDGE_DIM, generator=gen),
        y_action=torch.randint(0, 9, (num_nodes,), generator=gen), y_pair=y_pair,
        y_scene=torch.tensor([float(risky)]), gt_instance=torch.arange(num_nodes),
        scene_token=f"scene{seed}", sample_token=f"sample{seed}", num_nodes=num_nodes,
    )
