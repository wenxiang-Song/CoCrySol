"""Load existing cocrystal graphs once and collate paired graph/condition batches."""
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch, Data

from .preparation import ROOT, METHODS, NUMERIC_COLUMNS, read_csv, verify_input_manifest


def load_data(input_dir):
    input_dir = Path(input_dir)
    manifest = verify_input_manifest(input_dir)
    with np.load(input_dir / 'arrays.npz', allow_pickle=False) as storage:
        arrays = {name: storage[name].copy() for name in storage.files}
    _, inventory = read_csv(ROOT / manifest['graph_inventory'])
    cache = torch.load(ROOT / manifest['graph_cache'], map_location='cpu', weights_only=True)
    if (cache.get('node_dim'), cache.get('edge_dim')) != (177, 30):
        raise RuntimeError('Unexpected graph dimensions')
    if cache.get('feature_schema_sha256') != manifest['feature_schema_sha256']:
        raise RuntimeError('Cached and prepared graph schema differ')
    if len(cache['graphs']) != len(inventory) or len(inventory) != manifest['unique_graphs']:
        raise RuntimeError('Graph inventory/cache count mismatch')
    graphs = []
    for row, entry in zip(inventory, cache['graphs']):
        if row['graph_id'] != entry['graph_id'] or row['SMILES'] != entry['SMILES']:
            raise RuntimeError('Graph order or identity differs from prepared inventory')
        graph = Data(x=entry['x'], edge_index=entry['edge_index'], edge_attr=entry['edge_attr'],
                     num_nodes=entry['num_nodes'], smiles=entry['SMILES'], graph_id=entry['graph_id'])
        if graph.x.shape != (graph.num_nodes, 177) or graph.edge_attr.shape[1] != 30:
            raise RuntimeError('Invalid graph tensor dimensions')
        graph.validate(raise_on_error=True)
        graphs.append(graph)
    n = manifest['source_rows']
    for name in ['A_index', 'B_index', 'y']:
        if arrays[name].shape != (n,):
            raise RuntimeError('Unexpected array dimensions: ' + name)
    if arrays['numeric'].shape != (n, 4) or arrays['solvent_fp'].shape != (n, 2048):
        raise RuntimeError('Unexpected numeric/fingerprint array dimensions')
    if not np.isfinite(arrays['numeric']).all() or not np.isfinite(arrays['y']).all() or not np.isin(arrays['solvent_fp'], [0., 1.]).all():
        raise RuntimeError('Nonfinite or nonbinary prepared inputs')
    for name in ['A_index', 'B_index']:
        if arrays[name].dtype != np.int64 or not ((arrays[name] >= 0) & (arrays[name] < len(graphs))).all():
            raise RuntimeError('Invalid graph indices: ' + name)
    material = {'graphs': graphs, 'arrays': arrays, 'manifest': manifest}
    for method in METHODS:
        for fold in range(1, 6):
            split_indices(material, method, fold)
    return material


def split_indices(data, method, fold):
    if method not in METHODS or fold not in range(1, 6):
        raise ValueError('Expected method API/random and fold 1..5')
    arrays = data['arrays']
    result = {split: arrays[f'{method}_fold_{fold}_{split}'] for split in ('train', 'val', 'test')}
    n = data['manifest']['source_rows']
    if any(idx.dtype != np.int64 or idx.ndim != 1 or not len(idx) for idx in result.values()):
        raise RuntimeError('Invalid fold index arrays')
    if not np.array_equal(np.sort(np.concatenate(list(result.values()))), np.arange(n)):
        raise RuntimeError('Fold indices do not partition the source records exactly once')
    if method == 'API':
        groups = {split: set(arrays['A_index'][idx].tolist()) for split, idx in result.items()}
        if any(groups[a] & groups[b] for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]):
            raise RuntimeError('API identity leakage across fold splits')
    return result


def fit_numeric_scaler(data, train_idx, numeric_columns=None):
    idx = np.asarray(train_idx, dtype=np.int64)
    if idx.ndim != 1 or not len(idx):
        raise ValueError('Training indices must be a nonempty vector')
    columns = list(NUMERIC_COLUMNS if numeric_columns is None else numeric_columns)
    positions = [NUMERIC_COLUMNS.index(c) for c in columns]
    if columns not in [list(NUMERIC_COLUMNS), list(NUMERIC_COLUMNS[:2])]:
        raise ValueError('Expected all four numeric columns or ratio/temperature only')
    values = data['arrays']['numeric'][idx][:, positions]
    # Match the original tuned baseline, including its near-constant-feature
    # guard (plain std == 0 misses floating-point constant columns).
    fitted = StandardScaler().fit(values)
    mean, scale = fitted.mean_, fitted.scale_
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or not (scale > 0).all():
        raise RuntimeError('Invalid training-only numeric scaler')
    return {'mean': mean.tolist(), 'scale': scale.tolist(), 'columns': columns,
            'numeric_indices': positions}



class _Rows(Dataset):
    def __init__(self, indices):
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        return int(self.indices[position])


class _Collate:
    def __init__(self, data, scaler):
        self.graphs = data['graphs']
        self.arrays = data['arrays']
        self.mean = np.asarray(scaler['mean'], dtype=np.float64)
        self.scale = np.asarray(scaler['scale'], dtype=np.float64)
        self.numeric_indices = np.asarray(scaler['numeric_indices'], dtype=np.int64)
        n = len(self.numeric_indices)
        if n not in (2, 4) or self.mean.shape != (n,) or self.scale.shape != (n,) or not (self.scale > 0).all():
            raise ValueError('Unexpected numeric scaler dimensions')

    def __call__(self, row_indices):
        idx = np.asarray(row_indices, dtype=np.int64)
        arrays = self.arrays
        a = Batch.from_data_list([self.graphs[int(i)] for i in arrays['A_index'][idx]])
        b = Batch.from_data_list([self.graphs[int(i)] for i in arrays['B_index'][idx]])
        fp = arrays['solvent_fp'][idx].astype(np.float32, copy=False)
        numeric = ((arrays['numeric'][idx][:, self.numeric_indices] - self.mean) / self.scale).astype(np.float32)
        return {'a': a, 'b': b, 'solvent_fp': torch.from_numpy(fp),
                'numeric': torch.from_numpy(numeric),
                'target': torch.from_numpy(arrays['y'][idx].astype(np.float32)),
                'row_index': torch.from_numpy(idx)}


def make_loader(data, indices, scaler, batch_size, shuffle, num_workers, generator=None, device='cpu'):
    indices = np.asarray(indices, dtype=np.int64)
    if indices.ndim != 1 or not len(indices) or not ((indices >= 0) & (indices < data['manifest']['source_rows'])).all():
        raise ValueError('Expected nonempty in-range source row indices')
    if batch_size < 1 or num_workers < 0:
        raise ValueError('Invalid batch size or worker count')
    return DataLoader(_Rows(indices), batch_size=int(batch_size), shuffle=bool(shuffle),
        num_workers=int(num_workers), collate_fn=_Collate(data, scaler), generator=generator,
        pin_memory=torch.device(device).type == 'cuda', persistent_workers=num_workers > 0, drop_last=False)
