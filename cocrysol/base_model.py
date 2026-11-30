"""Shared pretrained AFP, solvent-conditioned interaction, late numeric fusion.

The native AFP molecular readout remains unchanged. Attention export is an
eval-only auxiliary return, not an extra pooling layer or a training objective.
"""
import hashlib
import importlib.util
from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import global_add_pool
from torch_geometric.utils import to_dense_batch

HERE = Path(__file__).resolve().parent
SOURCE_ENCODER_MODULE_PATH = HERE / 'pretraining_model.py'
PINNED_SCHEMA_SHA256 = '94b9d19600488e378d6e8e3434ffc22e4acb9f258bb5c42f49f063207d4d161c'
_spec = importlib.util.spec_from_file_location(
    '_single_solubility_afp_encoder', SOURCE_ENCODER_MODULE_PATH)
if _spec is None or _spec.loader is None:
    raise ImportError(f'Cannot import source AFPEncoder: {SOURCE_ENCODER_MODULE_PATH}')
_source = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_source)
AFPEncoder = _source.AFPEncoder

DEFAULT_ARCHITECTURE = dict(hidden_dim=128, graph_layers=4, timesteps=1,
    dropout=.2, solvent_dim=128, condition_dim=64, cross_dim=64,
    cross_heads=2, cross_dropout=.2, head_dim=128,
    cross_condition_source='solvent_only', numeric_fusion='late_direct',
    final_input_dim=388)
INITIALIZATION = dict(cross_up_init='zeros', film_gamma_beta_init='zeros',
                      role_embedding_init_std=.02)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class InteractionSolubilityAFP(nn.Module):
    """A/B graphs + solvent FP [B,2048] + scaled numeric [B,4] -> logS [B].

    A/B share all native AFP atom and molecular-readout parameters. Directional
    interaction modules and role embeddings distinguish their ordered roles.
    Numeric-column order is fixed by the input manifest, not inferred here.
    """
    def __init__(self, config):
        super().__init__()
        if not isinstance(config, Mapping):
            raise TypeError('config must be a mapping')
        self._architecture = dict(DEFAULT_ARCHITECTURE)
        tunable = {'dropout', 'cross_dropout', 'cross_dim'}
        # AFP tensor sizes remain compatible with the one source checkpoint.
        for key, expected in {**DEFAULT_ARCHITECTURE, **INITIALIZATION}.items():
            if key in tunable:
                continue
            if key in config and (isinstance(config[key], bool) or config[key] != expected):
                raise ValueError(f'{key} must equal {expected!r} for this experiment')
        self._architecture.update(INITIALIZATION)
        for key in tunable:
            self._architecture[key] = config.get(key, DEFAULT_ARCHITECTURE[key])
        for key in ('dropout', 'cross_dropout'):
            self._architecture[key] = _source._dropout(self._architecture[key])
        if self._architecture['cross_dim'] not in (32, 64):
            raise ValueError('cross_dim must be 32 or 64')
        self._finetune_mode = config.get('finetune_mode', 'frozen')
        p = self._architecture
        cross = p['cross_dim']
        self.encoder = AFPEncoder(p['hidden_dim'], p['graph_layers'],
                                  p['timesteps'], p['dropout'])
        self.solvent = nn.Sequential(nn.Linear(2048, 256), nn.ReLU(),
            nn.Dropout(p['dropout']), nn.Linear(256, 128), nn.ReLU())
        self.condition = nn.Sequential(nn.Linear(128, 64), nn.ReLU(),
                                       nn.Dropout(p['dropout']))
        self.down_projection = nn.Linear(128, cross)
        self.role_A = nn.Parameter(torch.empty(cross))
        self.role_B = nn.Parameter(torch.empty(cross))
        self.gamma_A, self.beta_A = nn.Linear(64, cross), nn.Linear(64, cross)
        self.gamma_B, self.beta_B = nn.Linear(64, cross), nn.Linear(64, cross)
        self.cross_A_from_B = nn.MultiheadAttention(cross, 2,
            dropout=p['cross_dropout'], batch_first=True)
        self.cross_B_from_A = nn.MultiheadAttention(cross, 2,
            dropout=p['cross_dropout'], batch_first=True)
        self.up_A, self.up_B = nn.Linear(cross, 128), nn.Linear(cross, 128)
        self.cross_dropout = nn.Dropout(p['cross_dropout'])
        self.head = nn.Sequential(nn.Linear(388, 128), nn.ReLU(),
                                 nn.Dropout(p['dropout']), nn.Linear(128, 1))
        for layer in (self.gamma_A, self.beta_A, self.gamma_B, self.beta_B,
                      self.up_A, self.up_B):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.normal_(self.role_A, std=p['role_embedding_init_std'])
        nn.init.normal_(self.role_B, std=p['role_embedding_init_std'])
        self.float()
        self.configure_finetuning(self._finetune_mode)

    def architecture_config(self):
        """Standalone constructor configuration, including initialization policy."""
        return {**self._architecture, 'finetune_mode': self._finetune_mode}

    def configure_finetuning(self, mode):
        if mode != 'frozen':
            raise ValueError('This CoCrySol experiment requires finetune_mode=frozen')
        self._finetune_mode = 'frozen'
        self.encoder.requires_grad_(False)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if mode and self._finetune_mode in ('readout', 'frozen'):
            # Frozen atom features are deterministic. Native readout still
            # propagates gradients to the trainable interaction residual.
            self.encoder.eval()
            if self._finetune_mode == 'readout':
                for name in ('mol_conv', 'mol_gru', 'lin2'):
                    getattr(self.encoder.native, name).train(True)
        return self

    def load_pretrained_encoder(self, path, expected_sha256=None):
        """Load only the full 128/4/1 AFP export; do not select any checkpoint.

        Apply full/readout/frozen migration policy after loading the same source
        tensors. Solvent, interaction and target heads are newly initialized.
        """
        path = Path(path).resolve()
        digest = _sha256(path)
        if expected_sha256 is not None and digest != str(expected_sha256).lower():
            raise ValueError('Pretrained encoder SHA256 mismatch')
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if not isinstance(checkpoint, Mapping):
            raise ValueError('Pretrained encoder must contain export metadata')
        required = {'format_version': 1, 'task': 'single_solute_solubility',
            'target_column': 'LogS(mol/L)', 'node_dim': 177, 'edge_dim': 30,
            'key_namespace': 'AFPEncoder.state_dict(): native.*',
            'contains_molecule_readout': True}
        for key, value in required.items():
            if checkpoint.get(key) != value:
                raise ValueError(f'Incompatible pretrained metadata: {key}')
        architecture = checkpoint.get('architecture')
        if not isinstance(architecture, Mapping):
            raise ValueError('Missing pretrained architecture metadata')
        for key in ('hidden_dim', 'graph_layers', 'timesteps'):
            if architecture.get(key) != DEFAULT_ARCHITECTURE[key]:
                raise ValueError(f'Incompatible pretrained architecture: {key}')
        provenance = checkpoint.get('provenance')
        if (not isinstance(provenance, Mapping) or
                provenance.get('feature_schema_sha256') != PINNED_SCHEMA_SHA256):
            raise ValueError('Incompatible pretrained atom/bond feature schema')
        state = checkpoint.get('state_dict')
        current = self.encoder.state_dict()
        if not isinstance(state, Mapping) or set(state) != set(current):
            raise ValueError('Full AFP encoder keys do not match (native.* required)')
        for key, tensor in state.items():
            if (not isinstance(tensor, torch.Tensor) or tensor.shape != current[key].shape
                    or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all()):
                raise ValueError(f'Incompatible pretrained tensor: {key}')
        if digest != _sha256(path):
            raise RuntimeError('Pretrained export changed while being read')
        self.encoder.load_state_dict(state, strict=True)
        self.configure_finetuning(self._finetune_mode)
        return {'path': str(path), 'sha256': digest, 'format_version': 1,
                'architecture': dict(architecture), 'node_dim': 177, 'edge_dim': 30,
                'feature_schema_sha256': PINNED_SCHEMA_SHA256,
                'contains_molecule_readout': True, 'loaded_tensors': len(state),
                'finetune_mode': self._finetune_mode,
                'encoder_trainable_parameters': sum(p.numel() for p in self.encoder.parameters() if p.requires_grad)}

    @staticmethod
    def _check_graph(graph, batch_size):
        if (graph.x.ndim != 2 or graph.x.shape[1] != 177 or
                graph.edge_attr.ndim != 2 or graph.edge_attr.shape[1] != 30 or
                graph.edge_index.ndim != 2 or graph.edge_index.shape[0] != 2):
            raise ValueError('Expected the fixed 177/30 molecular graph schema')
        if graph.x.dtype != torch.float32 or graph.edge_attr.dtype != torch.float32:
            raise TypeError('Graph node and bond features must be float32')
        if graph.batch.dtype != torch.long or graph.edge_index.dtype != torch.long:
            raise TypeError('Graph batch and edge indices must be int64')
        if graph.num_graphs != batch_size or len(graph.batch) != len(graph.x):
            raise ValueError('Graph and tabular batch sizes disagree')

    def _readout(self, atoms, batch, return_attention):
        """The source native Molecule Embedding + Predictor blocks, unchanged."""
        native = self.encoder.native
        row = torch.arange(len(batch), device=batch.device)
        molecular_edges = torch.stack([row, batch], dim=0)
        out = global_add_pool(atoms, batch).relu_()
        alpha = None
        readout_training = self.training and self._finetune_mode != 'frozen'
        for _ in range(native.num_timesteps):
            if return_attention:
                message, (_, alpha) = native.mol_conv(
                    (atoms, out), molecular_edges, return_attention_weights=True)
            else:
                message = native.mol_conv((atoms, out), molecular_edges)
            message = F.elu_(message)
            message = F.dropout(message, p=native.dropout, training=readout_training)
            out = native.mol_gru(message, out).relu_()
        out = F.dropout(out, p=native.dropout, training=readout_training)
        return native.lin2(out), None if alpha is None else alpha.squeeze(-1)

    @staticmethod
    def _interaction(module, query, other, query_mask, other_mask, export):
        # The prediction path always uses the same MHA kernel. Eval-only export
        # makes a second call solely to obtain weights; its output is not used.
        update = module(query, other, other, key_padding_mask=~other_mask,
                        need_weights=False)[0]
        update = update.masked_fill(~query_mask.unsqueeze(-1), 0.)
        weights = None
        if export:
            with torch.no_grad():
                weights = module(query, other, other, key_padding_mask=~other_mask,
                    need_weights=True, average_attn_weights=False)[1]
                valid = query_mask[:, None, :, None] & other_mask[:, None, None, :]
                weights = weights.masked_fill(~valid, 0.)
        return update, weights

    def forward(self, a, b, solvent_fp, numeric, return_attention=False):
        """If exporting, return (prediction, attention_dict), with tensors on device.

        alpha_A/B: flat native readout weights [N_A/B]; cross_A_from_B:
        [B,2,max_A,max_B], cross_B_from_A reverses the last axes. mask_A/B are
        True for valid atoms; ptr_A/B delimit flattened atoms, and batch_A/B map
        each flat atom to its sample. Padding weights are zero. Returned weights
        are detached, relative attention allocations, not signed contributions.
        """
        if return_attention and self.training:
            raise ValueError('Attention export is eval-only; call model.eval() first')
        if solvent_fp.ndim != 2 or solvent_fp.shape[1] != 2048:
            raise ValueError('solvent_fp must have shape [B,2048]')
        n = len(solvent_fp)
        if n < 1 or numeric.ndim != 2 or numeric.shape != (n, getattr(self, 'numeric_dim', 4)):
            raise ValueError('numeric feature count differs from the ablation architecture')
        if solvent_fp.dtype != torch.float32 or numeric.dtype != torch.float32:
            raise TypeError('Solvent fingerprints and scaled numeric features must be float32')
        self._check_graph(a, n)
        self._check_graph(b, n)
        h_A, h_B = self.encoder.encode_atoms(a), self.encoder.encode_atoms(b)
        # Numeric features enter ONLY the final head; even FiLM queries are
        # conditioned on solvent alone. Retain the full solvent embedding for
        # the head rather than routing it through the 64-dimensional condition.
        solvent = self.solvent(solvent_fp)
        c = self.condition(solvent)
        z_A, mask_A = to_dense_batch(self.down_projection(h_A), a.batch, batch_size=n)
        z_B, mask_B = to_dense_batch(self.down_projection(h_B), b.batch, batch_size=n)
        if not mask_A.any(dim=1).all() or not mask_B.any(dim=1).all():
            raise ValueError('Every A/B molecular graph must have at least one atom')
        z_A = (z_A + self.role_A).masked_fill(~mask_A.unsqueeze(-1), 0.)
        z_B = (z_B + self.role_B).masked_fill(~mask_B.unsqueeze(-1), 0.)
        q_A = ((1. + torch.tanh(self.gamma_A(c)))[:, None, :] * z_A
               + self.beta_A(c)[:, None, :]).masked_fill(~mask_A.unsqueeze(-1), 0.)
        q_B = ((1. + torch.tanh(self.gamma_B(c)))[:, None, :] * z_B
               + self.beta_B(c)[:, None, :]).masked_fill(~mask_B.unsqueeze(-1), 0.)
        # Both directions see the same original z_A/z_B, not sequential updates.
        u_A, weights_A = self._interaction(self.cross_A_from_B, q_A, z_B,
                                           mask_A, mask_B, return_attention)
        u_B, weights_B = self._interaction(self.cross_B_from_A, q_B, z_A,
                                           mask_B, mask_A, return_attention)
        # No outer normalization: zero up projections preserve source AFP atoms.
        h_A = h_A + self.cross_dropout(self.up_A(u_A[mask_A]))
        h_B = h_B + self.cross_dropout(self.up_B(u_B[mask_B]))
        g_A, alpha_A = self._readout(h_A, a.batch, return_attention)
        g_B, alpha_B = self._readout(h_B, b.batch, return_attention)
        prediction = self.head(torch.cat([g_A, g_B, solvent, numeric], dim=1)).squeeze(-1)
        if not return_attention:
            return prediction
        ptr_A = torch.cat([a.batch.new_zeros(1), torch.bincount(a.batch, minlength=n).cumsum(0)])
        ptr_B = torch.cat([b.batch.new_zeros(1), torch.bincount(b.batch, minlength=n).cumsum(0)])
        attention = dict(alpha_A=alpha_A, alpha_B=alpha_B,
            cross_A_from_B=weights_A, cross_B_from_A=weights_B,
            mask_A=mask_A, mask_B=mask_B, ptr_A=ptr_A, ptr_B=ptr_B,
            batch_A=a.batch, batch_B=b.batch)
        return prediction, {key: value.detach() for key, value in attention.items()}
