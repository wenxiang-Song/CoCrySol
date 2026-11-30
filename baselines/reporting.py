"""Per-model summaries; explicit collection never races between training workers."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = ('RF', 'SVR', 'GBRT', 'XGB', 'LGBM', 'GT', 'GIN', 'GCN', 'GAT', 'AFP')
METRICS = ('RMSE', 'MAE', 'R2', 'Pearson', 'Spearman')


def atomic_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        frame.to_csv(temporary, index=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_model_summary(folder):
    frame = pd.read_csv(folder / 'metrics_per_fold.csv')
    assert len(frame) == 30 and not frame.duplicated(['method', 'fold', 'split']).any()
    rows = []
    for (model, method, split), group in frame.groupby(['model', 'method', 'split'], sort=False):
        assert set(group['fold']) == {1, 2, 3, 4, 5}
        for metric in METRICS:
            values = group[metric]
            rows.append(dict(model=model, method=method, split=split, metric=metric,
                             mean=values.mean(), std=values.std(ddof=1),
                             n_valid=int(values.notna().sum()), n_folds=len(group)))
    summary = pd.DataFrame(rows)
    assert len(summary) == 30
    atomic_csv(summary, folder / 'metrics_summary.csv')
    return frame, summary


def collect():
    missing = [model for model in MODELS if not (ROOT / 'runs/baselines' / model / 'completion.json').exists()]
    if missing:
        raise RuntimeError('Incomplete models: ' + ', '.join(missing))
    details, summaries = [], []
    for model in MODELS:
        folder = ROOT / 'runs/baselines' / model
        marker = json.loads((folder / 'completion.json').read_text())
        assert marker['status'] == 'complete' and marker['training_tasks'] == 10
        detail, summary = write_model_summary(folder)
        details.append(detail)
        summaries.append(summary)
    atomic_csv(pd.concat(details, ignore_index=True), ROOT / 'runs/baselines' / 'all_metrics_per_fold.csv')
    combined = pd.concat(summaries, ignore_index=True)
    atomic_csv(combined, ROOT / 'runs/baselines' / 'all_metrics_summary.csv')
    for method in ('random', 'API'):
        selected = combined[(combined.method == method) & (combined.split == 'test')]
        wide = selected.pivot(index='model', columns='metric', values=['mean', 'std'])
        wide.columns = [f'{metric}_{stat}' for stat, metric in wide.columns]
        atomic_csv(wide.reset_index(), ROOT / 'runs/baselines' / f'{method}_test_comparison.csv')
    print('All ten models (100 fits) completed; summaries saved to', ROOT / 'runs/baselines')


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    collect()
