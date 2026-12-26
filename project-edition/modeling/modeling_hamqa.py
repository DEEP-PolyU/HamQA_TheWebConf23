"""Public HamQA forward path, adapted from DEEP-PolyU/HamQA_TheWebConf23.

The edge features, direction of aggregation and MLP parameter names follow the
active upstream decoder. Unused experimental classes are intentionally omitted.
"""
import torch
from torch import nn
from torch.nn import functional as F

from utils.layers import MLP


class HamLayer(nn.Module):
    """PyTorch equivalent of message(x_j, edge_attr) + PyG add aggregation."""
    def forward(self, nodes, edge_index, edge_embeddings):
        src, dst = edge_index
        messages = nodes[src] + edge_embeddings
        return torch.zeros_like(nodes).index_add_(0, dst, messages)


class HamQA_Messege_Passing(nn.Module):
    # Keep upstream spelling to aid comparison.
    def __init__(self, k, n_ntype, n_etype, hidden_size):
        super().__init__()
        self.n_ntype, self.n_etype = n_ntype, n_etype
        self.edge_encoder = nn.Sequential(
            MLP(n_etype + 2 * n_ntype, hidden_size, 1, 1, 0, layer_norm=True),
            nn.Sigmoid(),
        )
        self.gnn_layers = nn.ModuleList(HamLayer() for _ in range(k))
        self.regulator = MLP(1, hidden_size, 1, 1, 0, layer_norm=True)

    def forward(self, edge_index, edge_type, node_types, roots):
        source, target = edge_index
        edge_features = torch.cat([
            F.one_hot(edge_type, self.n_etype),
            F.one_hot(node_types[source], self.n_ntype),
            F.one_hot(node_types[target], self.n_ntype),
        ], dim=1)
        edges = self.edge_encoder(edge_features.float())
        nodes = edges.new_zeros((node_types.numel(), 1))
        for layer in self.gnn_layers:
            nodes = layer(nodes, edge_index, edges)
        # Each graph starts with the context node. No paddings or cross-graph edges.
        return self.regulator(nodes[roots])


class HamQA(nn.Module):
    def __init__(self, sent_dim, k=2, enc_dim=32, fc_dim=512, fc_layers=0, dropout=0.0):
        super().__init__()
        self.message = HamQA_Messege_Passing(k, 4, 38, enc_dim)
        self.fc = MLP(sent_dim, fc_dim, 1, fc_layers, dropout, layer_norm=True)

    def forward(self, sentence, graph):
        return self.fc(sentence) + self.message(*graph)


class LM_HamQA(nn.Module):
    """BERT/RoBERTa sentence encoder and additive graph decoder."""
    def __init__(self, encoder, **config):
        super().__init__()
        if encoder.config.model_type not in {"bert", "roberta"}:
            raise ValueError("Use a BERT or RoBERTa encoder with pooler output.")
        self.encoder = encoder
        self.decoder = HamQA(encoder.config.hidden_size, **config)
        for layer in self.decoder.modules():
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=0.02)
                nn.init.zeros_(layer.bias)

    def forward(self, tokens, graph, num_choices):
        vectors = self.encoder(**tokens, return_dict=True).pooler_output
        if vectors is None:
            raise ValueError("Encoder must return pooler_output.")
        return self.decoder(vectors, graph).reshape(-1, num_choices)
