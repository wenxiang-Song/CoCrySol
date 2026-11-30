"""Standard AFP encoder with a solvent/temperature head for single-solute logS.

The atomic and molecular representation follow PyG 2.7.0 AttentiveFP unchanged.
The source-task prediction head is separate from the transferable AFP encoder.
"""
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import AttentiveFP

NODE_DIM = 177
EDGE_DIM = 30
SOLVENT_FP_DIM = 2048
ARCHITECTURE_FIELDS = ('hidden_dim', 'graph_layers', 'timesteps', 'dropout',
                       'solvent_dim', 'head_dim')
ATOM_MODULES = frozenset(('lin1', 'gate_conv', 'gru', 'atom_convs', 'atom_grus'))


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(name + ' must be a positive integer')
    return value


def _dropout(value):
    value = float(value)
    if not 0. <= value < 1.:
        raise ValueError('dropout must lie in [0, 1)')
    return value


class AFPEncoder(nn.Module):
    """Shared 177/30 AFP graph encoder; state_dict keys are native.*.

    encode_atoms exposes the final atom-message-passing representation [N, h].
    It is an embedding, not a signed atom contribution or an attention heatmap.
    Use eval() when exporting deterministic representations.
    """
    def __init__(self, hidden_dim=128, num_layers=4, num_timesteps=1, dropout=.2):
        super().__init__()
        hidden_dim = _positive_integer(hidden_dim, 'hidden_dim')
        num_layers = _positive_integer(num_layers, 'num_layers')
        num_timesteps = _positive_integer(num_timesteps, 'num_timesteps')
        dropout = _dropout(dropout)
        self.native = AttentiveFP(in_channels=NODE_DIM, hidden_channels=hidden_dim,
            out_channels=hidden_dim, edge_dim=EDGE_DIM, num_layers=num_layers,
            num_timesteps=num_timesteps, dropout=dropout).float()

    def forward(self, graph):
        return self.native(graph.x, graph.edge_index, graph.edge_attr, graph.batch)

    def encode_atoms(self, graph):
        # Exact Atom Embedding block from the installed PyG 2.7.0 forward.
        native = self.native
        x = F.leaky_relu_(native.lin1(graph.x))
        h = F.elu_(native.gate_conv(x, graph.edge_index, graph.edge_attr))
        h = F.dropout(h, p=native.dropout, training=native.training)
        x = native.gru(h, x).relu_()
        for conv, gru in zip(native.atom_convs, native.atom_grus):
            h = conv(x, graph.edge_index)
            h = F.elu(h)
            h = F.dropout(h, p=native.dropout, training=native.training)
            x = gru(h, x).relu()
        return x

    def atom_encoder_state_dict(self):
        """Detached CPU clones with native INTERNAL names, excluding readout."""
        return {key: tensor.detach().cpu().clone()
                for key, tensor in self.native.state_dict().items()
                if key.split('.', 1)[0] in ATOM_MODULES}

    def load_atom_encoder_state_dict(self, state, strict=True):
        """Validate atom-only keys/shapes before loading; readout stays unchanged.

        strict=False permits a subset of atomic keys, but never readout keys or
        unknown keys. Full encoder weights use encoder.load_state_dict instead.
        """
        if not isinstance(state, Mapping):
            raise TypeError('Expected a mapping of native internal atomic keys to tensors')
        current = self.native.state_dict()
        expected = {key for key in current if key.split('.', 1)[0] in ATOM_MODULES}
        supplied = set(state)
        extra = supplied - expected
        missing = expected - supplied
        if extra:
            raise ValueError('Non-atomic or unknown encoder keys: ' + ', '.join(sorted(extra)))
        if strict and missing:
            raise ValueError('Missing atomic encoder keys: ' + ', '.join(sorted(missing)))
        for key, value in state.items():
            if not isinstance(value, torch.Tensor) or value.shape != current[key].shape:
                raise ValueError('Incompatible atom encoder tensor: ' + key)
        # Molecular readout keys are intentionally absent; all atom keys were
        # checked above, so strict=False here does not weaken the public contract.
        self.native.load_state_dict(dict(state), strict=False)
        return {'loaded_keys': len(supplied), 'missing_atom_keys': sorted(missing)}


class SingleSolubilityAFP(nn.Module):
    """Solute graph + solvent ECFP4 + standardized temperature -> logS [B]."""
    def __init__(self, config: dict):
        super().__init__()
        if not isinstance(config, Mapping):
            raise TypeError('config must be a mapping')
        absent = set(ARCHITECTURE_FIELDS) - set(config)
        if absent:
            raise ValueError('Missing architecture fields: ' + ', '.join(sorted(absent)))
        self._architecture = {key: config[key] for key in ARCHITECTURE_FIELDS}
        for key in ('hidden_dim', 'graph_layers', 'timesteps', 'solvent_dim', 'head_dim'):
            self._architecture[key] = _positive_integer(self._architecture[key], key)
        self._architecture['dropout'] = _dropout(self._architecture['dropout'])
        p = self._architecture
        self.encoder = AFPEncoder(p['hidden_dim'], p['graph_layers'], p['timesteps'], p['dropout'])
        s = p['solvent_dim']
        self.solvent = nn.Sequential(nn.Linear(SOLVENT_FP_DIM, 2 * s), nn.ReLU(),
            nn.Dropout(p['dropout']), nn.Linear(2 * s, s), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(p['hidden_dim'] + s + 1, p['head_dim']),
            nn.ReLU(), nn.Dropout(p['dropout']), nn.Linear(p['head_dim'], 1))
        self.float()

    def forward(self, graph, solvent_fp, temp_scaled):
        if solvent_fp.ndim != 2 or solvent_fp.shape[1] != SOLVENT_FP_DIM:
            raise ValueError('solvent_fp must have shape [B, 2048]')
        if temp_scaled.ndim != 2 or temp_scaled.shape != (len(solvent_fp), 1):
            raise ValueError('temp_scaled must have shape [B, 1]')
        if solvent_fp.dtype != torch.float32 or temp_scaled.dtype != torch.float32:
            raise TypeError('Solvent fingerprints and standardized temperature must be float32')
        solute = self.encoder(graph)
        solvent = self.solvent(solvent_fp)
        return self.head(torch.cat([solute, solvent, temp_scaled], dim=1)).squeeze(-1)

    def atom_encoder_state_dict(self):
        return self.encoder.atom_encoder_state_dict()

    def load_atom_encoder_state_dict(self, state, strict=True):
        return self.encoder.load_atom_encoder_state_dict(state, strict=strict)

    def architecture_config(self):
        return dict(self._architecture)
