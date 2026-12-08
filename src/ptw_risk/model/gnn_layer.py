"""
gnn_layer.py

One message-passing layer: GATv2-style attention with edge features (Brody et al.,
"How attentive are graph attention networks?", ICLR 2022, eq. 7, with the edge term of
PyG GATv2Conv), plus a log-confidence bias on the sender (spec §15):

    logit_ji = a^T LeakyReLU(W_s h_j + W_r h_i + W_e e_ji) + beta * log(conf_j + eps)
    alpha_ji = softmax over senders j of receiver i
    m_i      = sum_j alpha_ji W_s h_j
    h_i'     = LN(h_i + Dropout(m_i));  h_i'' = LN(h_i' + FFN(h_i'))

The bias multiplies each sender's un-normalised attention by conf_j^beta, so uncertain
detections speak more quietly. A receiver with no incoming edges keeps h_i (m_i = 0).

Edge direction: edge_index[0] = sender j, edge_index[1] = receiver i (spec §13.4).

Inputs : h [N, d], edge_index [2, E], edge_attr [E, edge_dim], conf [N]
Outputs: h [N, d]; optionally attention alpha [E, heads]
Used by: model/gnn.py
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax


@dataclass(frozen=True)
class LayerSizes:
    """Sizes of one attention layer."""

    hidden_dim: int
    edge_dim: int
    num_heads: int
    ffn_mult: int


@dataclass(frozen=True)
class AttentionSettings:
    """Non-size settings of one attention layer."""

    dropout: float
    leaky_relu_slope: float
    conf_bias_scale: float
    conf_eps: float


class EdgeAttentionLayer(MessagePassing):
    """GATv2-style attention layer with edge features, confidence bias, residual, LN, FFN."""

    def __init__(self, sizes: LayerSizes, settings: AttentionSettings) -> None:
        super().__init__(aggr="add", node_dim=0)
        self.sizes, self.settings = sizes, settings
        self.head_dim = sizes.hidden_dim // sizes.num_heads
        self.lin_sender = nn.Linear(sizes.hidden_dim, sizes.hidden_dim)
        self.lin_receiver = nn.Linear(sizes.hidden_dim, sizes.hidden_dim)
        self.lin_edge = nn.Linear(sizes.edge_dim, sizes.hidden_dim, bias=False)
        self.att = nn.Parameter(torch.empty(sizes.num_heads, self.head_dim))
        nn.init.xavier_uniform_(self.att)
        self.norm_msg = nn.LayerNorm(sizes.hidden_dim)
        self.norm_ffn = nn.LayerNorm(sizes.hidden_dim)
        self.ffn = nn.Sequential(nn.Linear(sizes.hidden_dim, sizes.ffn_mult * sizes.hidden_dim), nn.ReLU(),
                                 nn.Linear(sizes.ffn_mult * sizes.hidden_dim, sizes.hidden_dim))
        self.dropout = nn.Dropout(settings.dropout)
        self.last_attention: Tensor | None = None

    def forward(self, h: Tensor, edge_index: Tensor, edge_attr: Tensor, conf: Tensor) -> Tensor:
        """
        Args:
            h:          [N, d] node embeddings.
            edge_index: [2, E] (sender, receiver).
            edge_attr:  [E, edge_dim].
            conf:       [N] detection confidence in [0, 1] (1 for the ego).

        Returns:
            [N, d] updated embeddings. `self.last_attention` holds alpha [E, heads].
        """
        message = self.attend(h, edge_index, edge_attr, conf)                # [N, d]
        h = self.norm_msg(h + self.dropout(message))
        return self.norm_ffn(h + self.dropout(self.ffn(h)))

    def attend(self, h: Tensor, edge_index: Tensor, edge_attr: Tensor, conf: Tensor) -> Tensor:
        """Attention-weighted sum of sender messages per receiver, [N, d]."""
        heads = self.sizes.num_heads
        x_send = self.lin_sender(h).view(-1, heads, self.head_dim)          # [N, H, d/H]
        x_recv = self.lin_receiver(h).view(-1, heads, self.head_dim)        # [N, H, d/H]
        log_conf = torch.log(conf.clamp(min=0.0) + self.settings.conf_eps)  # [N]
        out = self.propagate(edge_index, x=(x_send, x_recv), edge_attr=edge_attr,
                             log_conf=log_conf, size=(h.shape[0], h.shape[0]))
        return out.reshape(-1, self.sizes.hidden_dim)

    def message(self, x_j: Tensor, x_i: Tensor, edge_attr: Tensor, log_conf_j: Tensor,
                index: Tensor, ptr: Tensor | None, size_i: int | None) -> Tensor:
        """Per-edge message alpha_ji * W_s h_j, [E, H, d/H]."""
        alpha = self.attention_weights(x_j, x_i, edge_attr, log_conf_j, (index, ptr, size_i))
        self.last_attention = alpha.detach()
        return x_j * self.dropout(alpha).unsqueeze(-1)

    def attention_weights(self, x_j: Tensor, x_i: Tensor, edge_attr: Tensor, log_conf_j: Tensor,
                          receivers: tuple) -> Tensor:
        """GATv2 logits plus the confidence bias, normalised per receiver: [E, H]."""
        edge = self.lin_edge(edge_attr).view(-1, self.sizes.num_heads, self.head_dim)
        hidden = F.leaky_relu(x_j + x_i + edge, self.settings.leaky_relu_slope)
        logits = (hidden * self.att).sum(dim=-1)                             # [E, H]
        logits = logits + self.settings.conf_bias_scale * log_conf_j.unsqueeze(-1)
        index, ptr, size_i = receivers
        return softmax(logits, index, ptr, size_i)
