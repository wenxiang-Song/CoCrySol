"""Five fixed graph encoders with a common role-ordered solubility regressor."""
import torch
from torch import nn
from torch_geometric.nn import (GCNConv, GINConv, GATConv, TransformerConv,
                                AttentiveFP, global_mean_pool)

KINDS = ('GT', 'GIN', 'GCN', 'GAT', 'AFP')
CONFIG = {'node_dim':177, 'edge_dim':30, 'hidden_dim':64, 'graph_layers':3,
          'graph_output':64, 'attention_heads':4, 'AFP_readout_timesteps':2,
          'dropout':0.2, 'shared_AB_encoder':True,
          'pooling':'mean for GT/GIN/GCN/GAT; native attentive readout for AFP',
          'solvent_branch':[2048,128,64], 'numeric_dim':2,
          'numeric_encoding':'train-only StandardScaler; direct concatenation',
          'fusion_dim':194, 'prediction_head':[194,64,1]}


class GraphEncoder(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in KINDS: raise ValueError(kind)
        self.kind = kind
        if kind == 'AFP':
            self.native = AttentiveFP(in_channels=177, hidden_channels=64, out_channels=64,
                edge_dim=30, num_layers=3, num_timesteps=2, dropout=.2)
        else:
            self.input = nn.Linear(177,64)
            self.layers = nn.ModuleList()
            self.dropout = nn.Dropout(.2)
            for _ in range(3):
                if kind == 'GCN': layer = GCNConv(64,64)
                elif kind == 'GIN':
                    layer = GINConv(nn.Sequential(nn.Linear(64,64), nn.ReLU(), nn.Linear(64,64)))
                elif kind == 'GAT': layer = GATConv(64,16,heads=4,edge_dim=30,dropout=.2)
                else: layer = TransformerConv(64,16,heads=4,edge_dim=30,dropout=.2)
                self.layers.append(layer)

    def forward(self, graph):
        if self.kind == 'AFP':
            return self.native(graph.x,graph.edge_index,graph.edge_attr,graph.batch)
        x = self.input(graph.x).relu()
        for layer in self.layers:
            x = layer(x,graph.edge_index,graph.edge_attr) if self.kind in ('GAT','GT') else layer(x,graph.edge_index)
            x = self.dropout(x.relu())
        return global_mean_pool(x,graph.batch)


class SolubilityRegressor(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.encoder = GraphEncoder(kind)
        self.solvent = nn.Sequential(nn.Linear(2048,128),nn.ReLU(),nn.Dropout(.2),
                                    nn.Linear(128,64),nn.ReLU())
        self.head = nn.Sequential(nn.Linear(194,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,1))

    def forward(self, a, b, solvent_fp, numeric):
        # Shared weights; separate graph inputs and ordered A/B fusion retain roles.
        return self.head(torch.cat([self.encoder(a),self.encoder(b),self.solvent(solvent_fp),numeric],dim=1)).squeeze(-1)
