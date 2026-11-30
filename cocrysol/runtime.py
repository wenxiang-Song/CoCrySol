"""Small persistence, metric and RNG helpers; no experiment starts on import."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile

import numpy as np
from scipy.stats import pearsonr, spearmanr
import torch

METRICS = ['RMSE', 'MAE', 'R2', 'Pearson', 'Spearman']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    with tempfile.NamedTemporaryFile('w', dir=path.parent, encoding='utf-8', delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
    os.replace(temporary, path)


def csv_write(path, records, columns=None):
    if columns is None:
        columns = list(records[0])
    with tempfile.NamedTemporaryFile('w', dir=path.parent, newline='', encoding='utf-8-sig', delete=False) as handle:
        temporary = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)
    os.replace(temporary, path)


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_tree(item) for item in value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def save_checkpoint(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(cpu_tree(value), temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def seed_all(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def get_rng():
    n = np.random.get_state()
    return {'python': random.getstate(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            'numpy': {'name': n[0], 'keys': torch.tensor(n[1].astype(np.int64)),
                      'position': n[2], 'has_gauss': n[3], 'cached_gaussian': n[4]}}


def set_rng(state):
    random.setstate(state['python'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])
    n = state['numpy']
    np.random.set_state((n['name'], n['keys'].numpy().astype(np.uint32), n['position'], n['has_gauss'], n['cached_gaussian']))


def metrics(y, prediction):
    y, prediction = np.asarray(y, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    if y.ndim != 1 or y.shape != prediction.shape or not len(y):
        raise ValueError('Metric inputs have incompatible shapes')
    if not np.isfinite(y).all() or not np.isfinite(prediction).all():
        raise ValueError('Nonfinite labels or predictions')
    residual = prediction - y
    variance = np.square(y - y.mean()).sum()
    varying = len(y) > 1 and np.std(y) > 0 and np.std(prediction) > 0
    result = {'RMSE': float(np.sqrt(np.square(residual).mean())), 'MAE': float(np.abs(residual).mean()),
              'R2': float(1 - np.square(residual).sum() / variance) if variance > 0 else None,
              'Pearson': float(pearsonr(y, prediction).statistic) if varying else None,
              'Spearman': float(spearmanr(y, prediction).statistic) if varying else None}
    return {key: value if value is None or math.isfinite(value) else None for key, value in result.items()}


def shutdown_loader(loader):
    iterator = getattr(loader, '_iterator', None)
    if iterator is not None:
        iterator._shutdown_workers()
        loader._iterator = None
