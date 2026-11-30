"""Frozen 177/30 PyG graphs and ECFP4 features compatible with the cocrystal task.

This module is imported lazily by the preparation entry point. It never reads the
full pretraining dataset, writes a full feature cache, or normalizes chemical states.
"""
import copy
import importlib.metadata
import json
from pathlib import Path
import tempfile

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator
import torch
from torch.nn import functional as F
from torch_geometric.data import Data, Batch
from torch_geometric.nn import AttentiveFP
from torch_geometric.utils.smiles import from_rdmol, x_map, e_map

ATOM_DIM = 177
BOND_DIM = 30
# Exact dictionary copied from the existing cocrystal feature_schema.json.
_PINNED_SCHEMA = json.loads('{"format_version": 1, "node_attributes": {"atomic_num": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118], "chirality": ["CHI_UNSPECIFIED", "CHI_TETRAHEDRAL_CW", "CHI_TETRAHEDRAL_CCW", "CHI_OTHER", "CHI_TETRAHEDRAL", "CHI_ALLENE", "CHI_SQUAREPLANAR", "CHI_TRIGONALBIPYRAMIDAL", "CHI_OCTAHEDRAL"], "degree": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], "formal_charge": [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6], "num_hs": [0, 1, 2, 3, 4, 5, 6, 7, 8], "num_radical_electrons": [0, 1, 2, 3, 4], "hybridization": ["UNSPECIFIED", "S", "SP", "SP2", "SP3", "SP3D", "SP3D2", "OTHER"], "is_aromatic": [false, true], "is_in_ring": [false, true]}, "bond_attributes": {"bond_type": ["UNSPECIFIED", "SINGLE", "DOUBLE", "TRIPLE", "QUADRUPLE", "QUINTUPLE", "HEXTUPLE", "ONEANDAHALF", "TWOANDAHALF", "THREEANDAHALF", "FOURANDAHALF", "FIVEANDAHALF", "AROMATIC", "IONIC", "HYDROGEN", "THREECENTER", "DATIVEONE", "DATIVE", "DATIVEL", "DATIVER", "OTHER", "ZERO"], "stereo": ["STEREONONE", "STEREOANY", "STEREOZ", "STEREOE", "STEREOCIS", "STEREOTRANS"], "is_conjugated": [false, true]}, "node_dim": 177, "edge_dim": 30, "encoding": "concatenated categorical one-hot; float32", "self_loops_in_cache": false, "two_directed_edges_per_bond": true, "normalization": "No neutralization, tautomer normalization, salt stripping, added hydrogens or kekulization.", "isotopes_explicitly_encoded": false, "3D_coordinates_included": false, "atom_order": "RDKit parsing of canonical isomeric SMILES"}')
_ATOM_MAP = _PINNED_SCHEMA['node_attributes']
_BOND_MAP = _PINNED_SCHEMA['bond_attributes']
FP_PARAMS = {'radius': 2, 'fpSize': 2048, 'includeChirality': True,
             'useBondTypes': True, 'countSimulation': False,
             'includeRingMembership': True}

if (list(x_map) != list(_ATOM_MAP) or x_map != _ATOM_MAP or
        list(e_map) != list(_BOND_MAP) or e_map != _BOND_MAP):
    raise RuntimeError('Installed PyG SMILES vocabulary/order differs from the frozen cocrystal schema')
if sum(map(len, _ATOM_MAP.values())) != ATOM_DIM or sum(map(len, _BOND_MAP.values())) != BOND_DIM:
    raise RuntimeError('Frozen graph dimensions are inconsistent')


def molecule(smiles):
    if not isinstance(smiles, str):
        raise ValueError('SMILES must be a string')
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError('Invalid/empty molecular SMILES: ' + repr(smiles))
    return mol


def canonical(smiles):
    return Chem.MolToSmiles(molecule(smiles), isomericSmiles=True)


def schema():
    return copy.deepcopy(_PINNED_SCHEMA)


def _one_hot(categories, mapping):
    if categories.dtype != torch.long or categories.ndim != 2 or categories.shape[1] != len(mapping):
        raise ValueError('Invalid categorical feature tensor')
    blocks = []
    for index, values in enumerate(mapping.values()):
        col = categories[:, index]
        if col.numel() and not bool(((col >= 0) & (col < len(values))).all()):
            raise ValueError('Category outside the frozen PyG vocabulary')
        blocks.append(F.one_hot(col, num_classes=len(values)).to(torch.float32))
    return torch.cat(blocks, dim=1)


def graph(smiles, graph_id=None):
    # Canonical parsing order is required for reproducible atom correspondence.
    smiles = canonical(smiles)
    mol = molecule(smiles)
    raw = from_rdmol(mol)
    result = {'SMILES': smiles, 'num_nodes': mol.GetNumAtoms(),
              'x': _one_hot(raw.x, _ATOM_MAP), 'edge_index': raw.edge_index.clone(),
              'edge_attr': _one_hot(raw.edge_attr, _BOND_MAP),
              'atom_categories': raw.x.clone(), 'bond_categories': raw.edge_attr.clone()}
    if graph_id is not None:
        if isinstance(graph_id, np.generic):
            graph_id = graph_id.item()
        if not isinstance(graph_id, (str, int)):
            raise TypeError('graph_id must be a plain string or integer')
        result['graph_id'] = graph_id
    validate_graph(result)
    return result


def validate_graph(g):
    n = g['num_nodes']
    edge_index = g['edge_index']
    e = edge_index.shape[1]
    assert n >= 1 and g['x'].shape == (n, ATOM_DIM) and g['edge_attr'].shape == (e, BOND_DIM)
    assert edge_index.dtype == torch.long and edge_index.shape == (2, e)
    assert g['x'].dtype == g['edge_attr'].dtype == torch.float32
    assert torch.equal(g['x'], _one_hot(g['atom_categories'], _ATOM_MAP))
    assert torch.equal(g['edge_attr'], _one_hot(g['bond_categories'], _BOND_MAP))
    for field, mapping in [('x', _ATOM_MAP), ('edge_attr', _BOND_MAP)]:
        value = g[field]
        assert bool(torch.isfinite(value).all()) and bool(((value == 0) | (value == 1)).all())
        offset = 0
        for categories in mapping.values():
            assert bool((value[:, offset:offset + len(categories)].sum(dim=1) == 1).all())
            offset += len(categories)
    assert as_pyg(g).validate(raise_on_error=True)
    edges = {tuple(pair): i for i, pair in enumerate(edge_index.t().tolist())}
    assert len(edges) == e and e % 2 == 0
    for (start, end), index in edges.items():
        assert start != end and 0 <= start < n and 0 <= end < n
        assert (end, start) in edges
        assert torch.equal(g['edge_attr'][index], g['edge_attr'][edges[end, start]])
    mol = molecule(g['SMILES'])
    assert g['SMILES'] == canonical(g['SMILES'])
    assert n == mol.GetNumAtoms() and e == 2 * mol.GetNumBonds()


def as_pyg(g):
    return Data(x=g['x'], edge_index=g['edge_index'], edge_attr=g['edge_attr'],
                num_nodes=g['num_nodes'], smiles=g['SMILES'])


def fingerprints(smiles_list, params):
    if dict(params) != FP_PARAMS:
        raise ValueError('Fingerprint parameters must exactly match the existing ECFP4 settings')
    generator = rdFingerprintGenerator.GetMorganGenerator(**params)
    if not smiles_list:
        return np.empty((0, 2048), dtype=np.uint8)
    matrix = np.stack([generator.GetFingerprintAsNumPy(molecule(canonical(s)))
                       for s in smiles_list]).astype(np.uint8)
    assert matrix.shape == (len(smiles_list), 2048) and np.isin(matrix, [0, 1]).all()
    return matrix


def load_solute_graphs(path):
    # Never pickle RDKit Mol, PyG Data, numpy arrays, or arbitrary Python objects.
    cache = torch.load(Path(path), map_location='cpu', weights_only=True)
    if not isinstance(cache, dict) or 'graphs' not in cache:
        raise ValueError('Expected a pure-tensor graph-cache dictionary')
    if cache.get('node_dim', ATOM_DIM) != ATOM_DIM or cache.get('edge_dim', BOND_DIM) != BOND_DIM:
        raise ValueError('Incompatible cached graph dimensions')
    result = {}
    for entry in cache['graphs']:
        validate_graph(entry)
        if entry['SMILES'] in result:
            raise ValueError('Duplicate canonical solute in graph cache')
        result[entry['SMILES']] = as_pyg(entry)
    return result


def check_environment():
    """Tiny CPU smoke check on six synthetic structures; no real labels or full cache."""
    torch.set_num_threads(2)
    torch.manual_seed(42)
    examples = ['O', 'CCO', 'C[N+](=O)[O-]', 'N[C@@H](C)C(=O)O', 'F/C=C/F', 'F/C=C\\F']
    entries = [graph(smiles, str(i)) for i, smiles in enumerate(examples)]
    assert entries[0]['edge_index'].shape == (2, 0)
    assert entries[0]['edge_attr'].shape == (0, BOND_DIM)
    charges = [_ATOM_MAP['formal_charge'][i] for i in entries[2]['atom_categories'][:, 3].tolist()]
    assert -1 in charges and 1 in charges
    # A chirality counterpart is used only for this check, without creating a dataset cache.
    opposite = graph('N[C@H](C)C(=O)O')
    assert not torch.equal(entries[3]['x'], opposite['x'])
    assert not torch.equal(entries[4]['edge_attr'], entries[5]['edge_attr'])
    bits = fingerprints(examples, FP_PARAMS)
    assert bits.dtype == np.uint8 and (bits.sum(axis=1) > 0).all()
    batch = Batch.from_data_list([as_pyg(g) for g in entries])
    restored_batch = batch.to_data_list()
    for entry, restored in zip(entries, restored_batch):
        assert torch.equal(entry['x'], restored.x)
        assert torch.equal(entry['edge_index'], restored.edge_index)
        assert torch.equal(entry['edge_attr'], restored.edge_attr)
    model = AttentiveFP(in_channels=ATOM_DIM, hidden_channels=16, out_channels=8,
                        edge_dim=BOND_DIM, num_layers=2, num_timesteps=2, dropout=0.)
    output = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
    assert output.shape == (len(entries), 8) and torch.isfinite(output).all()
    output.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    with tempfile.TemporaryDirectory(prefix='pretrain_feature_smoke_', dir='/tmp') as temp:
        path = Path(temp) / 'graphs.pt'
        torch.save({'graphs': entries, 'node_dim': ATOM_DIM, 'edge_dim': BOND_DIM}, path)
        loaded = torch.load(path, map_location='cpu', weights_only=True)
        lookup = load_solute_graphs(path)
        assert len(lookup) == len(entries)
        for a, b in zip(entries, loaded['graphs']):
            for key in ('x', 'edge_index', 'edge_attr', 'atom_categories', 'bond_categories'):
                assert torch.equal(a[key], b[key])
    return {'all_checks_passed': True,
            'versions': {name: importlib.metadata.version(name)
                         for name in ('torch', 'torch-geometric', 'rdkit', 'numpy')},
            'node_dim': ATOM_DIM, 'edge_dim': BOND_DIM, 'fp_dim': 2048,
            'toy_SMILES': examples, 'device': 'cpu',
            'checks': ['frozen_schema_exact_match', 'zero_edge_graph', 'formal_charge_retained',
                       'chirality_distinction', 'EZ_distinction', 'binary_fingerprints',
                       'batch_and_unbatch', 'AFP_forward_backward', 'weights_only_cache_reload'],
            'real_dataset_graphs_generated': False, 'real_dataset_training_performed': False}
