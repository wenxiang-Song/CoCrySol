"""Load immutable structural inputs once and collate ordinary CPU graph batches."""
from pathlib import Path
import json

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch, Data

from .pretraining_inputs import ROOT, read_csv, verify_input_manifest


def load_data(input_dir):
    input_dir = Path(input_dir)
    manifest = verify_input_manifest(input_dir)
    with np.load(input_dir / 'arrays.npz', allow_pickle=False) as storage:
        arrays = {name: storage[name].copy() for name in storage.files}
    scaler = json.loads((input_dir / 'scalers.json').read_text(encoding='utf-8'))
    _, inventory = read_csv(ROOT / manifest['solute_inventory'])
    _, solvent_inventory = read_csv(ROOT / manifest['solvent_inventory'])
    payload = torch.load(ROOT / manifest['graph_cache'], map_location='cpu', weights_only=True)
    if (payload.get('node_dim'), payload.get('edge_dim')) != (177, 30):
        raise RuntimeError('Unexpected graph-cache dimensions')
    if payload.get('feature_schema_sha256') != manifest['feature_schema_sha256']:
        raise RuntimeError('Graph cache and prepared feature schema differ')
    cached = payload['graphs']
    if len(cached) != len(inventory) or len(cached) != manifest['unique_solutes']:
        raise RuntimeError('Solute inventory/cache count mismatch')
    graphs = []
    for entry, row in zip(cached, inventory):
        if entry['graph_id'] != row['graph_id'] or entry['SMILES'] != row['SMILES']:
            raise RuntimeError('Graph cache order differs from the solute-index inventory')
        if entry['x'].shape != (entry['num_nodes'], 177) or entry['edge_attr'].shape[1] != 30:
            raise RuntimeError('Invalid graph tensor dimensions: ' + row['graph_id'])
        graph = Data(x=entry['x'], edge_index=entry['edge_index'], edge_attr=entry['edge_attr'],
                     num_nodes=entry['num_nodes'], smiles=entry['SMILES'], graph_id=entry['graph_id'])
        graph.validate(raise_on_error=True)
        graphs.append(graph)
    n = manifest['source_rows']
    for name in ('solute_index', 'solvent_index', 'temperature_K', 'y'):
        if arrays[name].shape != (n,):
            raise RuntimeError('Unexpected numeric array shape: ' + name)
    for name in ('solute_index', 'solvent_index', 'train_idx', 'val_idx', 'test_idx'):
        if arrays[name].dtype != np.int64:
            raise RuntimeError('Expected int64 indices: ' + name)
    if arrays['solvent_fp'].dtype != np.uint8 or arrays['solvent_fp'].shape != (len(solvent_inventory), 2048):
        raise RuntimeError('Unexpected solvent fingerprint matrix')
    if not ((arrays['solute_index'] >= 0) & (arrays['solute_index'] < len(graphs))).all():
        raise RuntimeError('Solute index outside graph cache')
    if not ((arrays['solvent_index'] >= 0) & (arrays['solvent_index'] < len(solvent_inventory))).all():
        raise RuntimeError('Solvent index outside fingerprint matrix')
    if not np.isfinite(arrays['temperature_K']).all() or not np.isfinite(arrays['y']).all():
        raise RuntimeError('Nonfinite numeric training inputs')
    parts = [arrays[s + '_idx'] for s in ('train', 'val', 'test')]
    combined = np.concatenate(parts)
    if len(combined) != n or not np.array_equal(np.sort(combined), np.arange(n)):
        raise RuntimeError('Split indices do not partition the prepared dataset')
    group_sets = [set(arrays['solute_index'][p].tolist()) for p in parts]
    if any(group_sets[i] & group_sets[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise RuntimeError('Solute identities overlap between source train/val/test')
    mean, scale = scaler['Temperature_K']['mean'], scaler['Temperature_K']['scale']
    train_temperature = arrays['temperature_K'][arrays['train_idx']]
    if not np.isfinite(scale) or scale <= 0:
        raise RuntimeError('Invalid temperature scaler')
    if not np.isclose(mean, train_temperature.mean(), rtol=0, atol=1e-10) or not np.isclose(scale, train_temperature.std(ddof=0), rtol=0, atol=1e-10):
        raise RuntimeError('Temperature scaler was not fitted to the prepared training rows')
    return {'graphs': graphs, 'arrays': arrays, 'scaler': scaler, 'manifest': manifest}


class _Rows(Dataset):
    def __init__(self, indices):
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        return int(self.indices[position])


class _Collate:
    def __init__(self, material):
        self.graphs = material['graphs']
        self.arrays = material['arrays']
        self.mean = material['scaler']['Temperature_K']['mean']
        self.scale = material['scaler']['Temperature_K']['scale']

    def __call__(self, row_indices):
        idx = np.asarray(row_indices, dtype=np.int64)
        arrays = self.arrays
        batch = Batch.from_data_list([self.graphs[int(i)] for i in arrays['solute_index'][idx]])
        fp = arrays['solvent_fp'][arrays['solvent_index'][idx]].astype(np.float32)
        temperature = ((arrays['temperature_K'][idx] - self.mean) / self.scale).astype(np.float32).reshape(-1, 1)
        target = arrays['y'][idx].astype(np.float32)
        return {'graph': batch, 'solvent_fp': torch.from_numpy(fp),
                'temperature': torch.from_numpy(temperature), 'target': torch.from_numpy(target),
                'row_index': torch.from_numpy(idx)}


def make_loader(data, indices, batch_size, shuffle, num_workers, generator=None, device='cpu'):
    if batch_size < 1 or num_workers < 0:
        raise ValueError('batch_size must be positive and num_workers nonnegative')
    indices = np.asarray(indices, dtype=np.int64)
    if indices.ndim != 1 or len(indices) == 0:
        raise ValueError('Loader indices must be a nonempty one-dimensional array')
    if not ((indices >= 0) & (indices < data['manifest']['source_rows'])).all():
        raise ValueError('Loader row index outside source dataset')
    return DataLoader(_Rows(indices), batch_size=int(batch_size), shuffle=bool(shuffle),
                      num_workers=int(num_workers), collate_fn=_Collate(data), generator=generator,
                      pin_memory=torch.device(device).type == 'cuda',
                      persistent_workers=num_workers > 0, drop_last=False)
