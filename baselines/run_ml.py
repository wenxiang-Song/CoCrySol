"""Prepare shared inputs; each model process runs random/API folds sequentially."""
import argparse
from collections import Counter
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import logging
import math
import os
from pathlib import Path
import platform
import tempfile
import time

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INPUTS = ROOT / '.cache/baselines/ml'
MODELS = ('LGBM', 'GBRT', 'XGB', 'RF', 'SVR')
SCALARS = ['A_B_Ratio', 'Temp_C']
COLUMNS = ['split', 'A_SMILES', 'B_SMILES', 'Solvent_SMILES'] + SCALARS + ['logS_A']
FEATURES = [role + '_FP_' + str(i) for role in ('A', 'B', 'Solvent') for i in range(2048)] + SCALARS
LOG = logging.getLogger('ml_baselines')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized(obj):
    if isinstance(obj, dict): return {str(k): normalized(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [normalized(v) for v in obj]
    if isinstance(obj, np.generic): return normalized(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj): return None
    return obj


def dump(path, value):
    atomic_write(path, (json.dumps(normalized(value), ensure_ascii=False, indent=2,
                                   allow_nan=False) + '\n').encode('utf-8'))


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        handle.write(data)
        temp = Path(handle.name)
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def canonical(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError('Invalid SMILES: ' + repr(smiles))
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def versions():
    return {'python': platform.python_version(), **{name: importlib.metadata.version(name)
        for name in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'rdkit', 'lightgbm', 'xgboost', 'joblib')}}


def prepare():
    """Only this command writes common inputs; workers read them without mutation."""
    files = [ROOT / '.cache/features/fingerprint.csv'] + [
        ROOT / 'data/splits' / method / f'fold_{fold}.csv'
        for method in ('random', 'API') for fold in range(1, 6)]
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in files}
    if (INPUTS / 'manifest.json').exists():
        manifest = verify_inputs()
        if manifest['source_sha256'] != hashes:
            raise RuntimeError('Inputs changed; archive this experiment and prepare a new experiment directory.')
        LOG.info('Existing shared inputs verified; no cache was overwritten.')
        return
    if INPUTS.exists() and any(INPUTS.iterdir()):
        raise FileExistsError('Incomplete inputs directory exists; archive it before preparing again.')
    LOG.info('Preparing fingerprint lookup and ten frozen splits')
    fp = pd.read_csv(files[0])
    assert fp.columns.tolist() == ['SMILES'] + ['FP_' + str(i) for i in range(2048)]
    assert not fp.isna().any().any() and not fp.SMILES.duplicated().any()
    bits = fp.iloc[:, 1:].to_numpy()
    assert np.isin(bits, [0, 1]).all() and (bits.sum(axis=1) > 0).all()
    canonical_cache = {}
    def canon(s):
        if s not in canonical_cache: canonical_cache[s] = canonical(s)
        return canonical_cache[s]
    lookup = {canon(s): bits[i].astype(np.float32) for i, s in enumerate(fp.SMILES)}
    assert len(lookup) == len(fp)
    reference, memberships, counts = None, [], []
    for method in ('random', 'API'):
        fixed_test, validation_counts = None, None
        for fold in range(1, 6):
            path = ROOT / 'data/splits' / method / f'fold_{fold}.csv'
            frame = pd.read_csv(path, usecols=COLUMNS).loc[:, COLUMNS]
            assert frame.columns.tolist() == COLUMNS and len(frame) == 1284
            assert not frame.isna().any().any() and set(frame.split) == {'train', 'val', 'test'}
            assert np.isfinite(frame[SCALARS + ['logS_A']].to_numpy(dtype=float)).all()
            if reference is None: reference = frame.drop(columns='split')
            else: pd.testing.assert_frame_equal(reference, frame.drop(columns='split'))
            for col in ('A_SMILES', 'B_SMILES', 'Solvent_SMILES'):
                assert all(canon(s) in lookup for s in frame[col])
            test = frame.split.eq('test').to_numpy()
            if fixed_test is None:
                fixed_test = test
                validation_counts = np.zeros(len(frame), dtype=int)
            assert np.array_equal(test, fixed_test) and int(test.sum()) == 193
            validation_counts += frame.split.eq('val').to_numpy()
            api_counts = Counter(canon(s) for s in frame.A_SMILES)
            if method == 'API':
                groups = {part: {canon(s) for s in frame.loc[frame.split.eq(part), 'A_SMILES']}
                          for part in ('train', 'val', 'test')}
                assert not groups['train'] & groups['val']
                assert not groups['train'] & groups['test']
                assert not groups['val'] & groups['test']
                assert not set(k for k, _ in api_counts.most_common(3)) & groups['test']
            memberships.extend({'method': method, 'fold': fold, 'row_index': i, 'split': part}
                               for i, part in enumerate(frame.split))
            counts.append({'method': method, 'fold': fold,
                           **{part: int(frame.split.eq(part).sum()) for part in ('train', 'val', 'test')}})
        assert (validation_counts[~fixed_test] == 1).all() and (validation_counts[fixed_test] == 0).all()
    matrix = np.concatenate([np.stack([lookup[canon(s)] for s in reference[col]])
                             for col in ('A_SMILES', 'B_SMILES', 'Solvent_SMILES')] +
                            [reference[SCALARS].to_numpy(dtype=np.float32)], axis=1)
    assert matrix.shape == (1284, 6146) and np.isfinite(matrix).all()
    INPUTS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(INPUTS / 'feature_matrix.npz', X=matrix, y=reference.logS_A.to_numpy(dtype=float))
    reference.to_csv(INPUTS / 'row_metadata.csv', index=False)
    pd.DataFrame(memberships).to_csv(INPUTS / 'split_membership.csv', index=False)
    pd.DataFrame(counts).to_csv(INPUTS / 'split_counts.csv', index=False)
    pd.DataFrame({'index': range(6146), 'feature': FEATURES}).to_csv(INPUTS / 'feature_columns.csv', index=False)
    cache_hashes = {p.name: sha(p) for p in INPUTS.iterdir() if p.is_file()}
    dump(INPUTS / 'manifest.json', {'rows': 1284, 'features': 6146, 'custom_features_used': False,
         'source_sha256': hashes, 'cache_sha256': cache_hashes, 'versions': versions(),
         'script_sha256_at_preparation': sha(Path(__file__)), 'all_input_checks_passed': True})
    assert all(sha(ROOT / p) == digest for p, digest in hashes.items())
    LOG.info('SHARED INPUTS READY: 1284 rows, 6146 features, 10 splits; no training performed')


def verify_inputs():
    manifest = json.loads((INPUTS / 'manifest.json').read_text())
    assert manifest['all_input_checks_passed'] and not manifest['custom_features_used']
    for relative, digest in manifest['source_sha256'].items():
        if sha(ROOT / relative) != digest: raise RuntimeError('Source changed: ' + relative)
    for name, digest in manifest['cache_sha256'].items():
        if sha(INPUTS / name) != digest: raise RuntimeError('Shared cache changed: ' + name)
    if versions() != manifest['versions']:
        raise RuntimeError('Environment differs from preparation; use the prepared cocrystal_ml environment.')
    return manifest


def make_model(name, threads):
    if name == 'LGBM':
        from lightgbm import LGBMRegressor
        return LGBMRegressor(random_state=42, n_jobs=threads, verbosity=-1)
    if name == 'GBRT':
        from sklearn.ensemble import GradientBoostingRegressor
        return GradientBoostingRegressor(random_state=42)
    if name == 'XGB':
        from xgboost import XGBRegressor
        return XGBRegressor(random_state=42, n_jobs=threads, device='cpu')
    if name == 'RF':
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(random_state=42, n_jobs=threads)
    if name == 'SVR':
        from sklearn.compose import ColumnTransformer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVR
        preprocessing = ColumnTransformer([
            ('fingerprints', 'passthrough', slice(0, 6144)),
            ('numeric', StandardScaler(), slice(6144, 6146))])
        return Pipeline([('preprocessing', preprocessing), ('regressor', SVR())])
    raise ValueError(name)


def model_params(model, name):
    return model.named_steps['regressor'].get_params() if name == 'SVR' else model.get_params()


def model_input(x, name):
    # Consistent feature names avoid sklearn/LightGBM feature-name warnings.
    return pd.DataFrame(x, columns=FEATURES) if name == 'LGBM' else x


def metric_values(y, prediction):
    variable = np.ptp(y) > 0 and np.ptp(prediction) > 0
    return {'RMSE': float(np.sqrt(mean_squared_error(y, prediction))),
            'MAE': float(mean_absolute_error(y, prediction)), 'R2': float(r2_score(y, prediction)),
            'Pearson': float(pearsonr(y, prediction).statistic) if variable else np.nan,
            'Spearman': float(spearmanr(y, prediction).statistic) if variable else np.nan}


def signature(name, threads, manifest):
    params = normalized(model_params(make_model(name, threads), name))
    info = {'model': name, 'threads': threads, 'parameters': params, 'versions': versions(),
            'source_sha256': manifest['source_sha256'], 'cache_sha256': manifest['cache_sha256'],
            'script_sha256': sha(Path(__file__)), 'seed': 42,
            'preprocessing': 'Only numeric 2 columns standardized on fold train' if name == 'SVR' else 'No scaling'}
    digest = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
    return info, digest


def validate_done(folder, tag, run_signature):
    marker = folder / 'tasks' / (tag + '.json')
    if not marker.exists(): return None
    task = json.loads(marker.read_text())
    if task['run_signature'] != run_signature:
        raise RuntimeError('Task configuration changed; cannot resume: ' + tag)
    for relative, digest in task['file_sha256'].items():
        if not (folder / relative).exists() or sha(folder / relative) != digest:
            raise RuntimeError('Completed task artifact changed/missing: ' + relative)
    return task


def train(name, threads, resume):
    manifest = verify_inputs()
    locks = HERE / 'locks'; locks.mkdir(exist_ok=True)
    with (locks / (name + '.lock')).open('a') as lock:
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError(name + ' is already running')
        folder = ROOT / 'runs/baselines' / name
        info, run_signature = signature(name, threads, manifest)
        if folder.exists():
            if not resume: raise FileExistsError('Results exist for ' + name + '; explicitly use --resume or archive them.')
            config = json.loads((folder / 'run_config.json').read_text())
            if config['run_signature'] != run_signature:
                raise RuntimeError('Code/inputs/parameters differ; cannot resume ' + name)
        else:
            folder.mkdir(parents=True)
            for child in ('models', 'predictions', 'tasks'): (folder / child).mkdir()
            dump(folder / 'run_config.json', {**info, 'run_signature': run_signature})
        data = np.load(INPUTS / 'feature_matrix.npz')
        x, y = data['X'], data['y']
        rows = pd.read_csv(INPUTS / 'row_metadata.csv')
        membership = pd.read_csv(INPUTS / 'split_membership.csv')
        records, count, started = [], 0, time.monotonic()
        for method in ('random', 'API'):
            for fold in range(1, 6):
                count += 1; tag = f'{method}_fold_{fold}'
                task = validate_done(folder, tag, run_signature)
                if task:
                    records.extend(task['metrics'])
                    LOG.info('[%02d/10] VERIFIED AND SKIPPED %s %s', count, name, tag)
                    continue
                LOG.info('[%02d/10] START model=%s method=%s fold=%d', count, name, method, fold)
                began = time.monotonic()
                selected = membership[(membership.method == method) & (membership.fold == fold)].sort_values('row_index')
                assert np.array_equal(selected.row_index, np.arange(len(y)))
                labels = selected.split.to_numpy(); train_mask = labels == 'train'
                model = make_model(name, threads)
                model.fit(model_input(x[train_mask], name), y[train_mask])
                prediction = np.asarray(model.predict(model_input(x, name)), dtype=float)
                if not np.isfinite(prediction).all(): raise RuntimeError('Nonfinite prediction: ' + tag)
                if name == 'SVR':
                    scaler = model.named_steps['preprocessing'].named_transformers_['numeric']
                    assert np.allclose(scaler.mean_, x[train_mask, 6144:].mean(axis=0, dtype=np.float64))
                model_path = folder / 'models' / (tag + '.joblib')
                joblib.dump({'model': model, 'feature_names': FEATURES, 'algorithm': name,
                             'method': method, 'fold': fold, 'run_signature': run_signature}, model_path, compress=3)
                restored = joblib.load(model_path)['model']
                assert np.allclose(restored.predict(model_input(x, name)), prediction, rtol=0, atol=1e-12)
                prediction_path = folder / 'predictions' / (tag + '.csv')
                output = rows.copy(); output.insert(0, 'split', labels); output.insert(0, 'row_index', np.arange(len(y)))
                output['y_true'], output['y_pred'] = y, prediction
                output['residual_pred_minus_true'] = prediction - y
                output.to_csv(prediction_path, index=False)
                backend_path = None
                if name == 'XGB':
                    backend_path = folder / 'models' / (tag + '_backend_config.json')
                    backend_path.write_text(model.get_booster().save_config() + '\n')
                if name == 'LGBM':
                    backend_path = folder / 'models' / (tag + '_backend_model.txt')
                    model.booster_.save_model(str(backend_path))
                task_metrics = []
                for part in ('train', 'val', 'test'):
                    mask = labels == part
                    metrics = {'model': name, 'method': method, 'fold': fold, 'split': part,
                               'n': int(mask.sum()), 'n_features': 6146, **metric_values(y[mask], prediction[mask])}
                    task_metrics.append(metrics)
                    LOG.info('[%02d/10] %s RMSE=%.5f MAE=%.5f R2=%.5f Pearson=%.5f Spearman=%.5f',
                       count, part, *[metrics[k] for k in ('RMSE', 'MAE', 'R2', 'Pearson', 'Spearman')])
                artifacts = [model_path, prediction_path] + ([backend_path] if backend_path else [])
                dump(folder / 'tasks' / (tag + '.json'), {'status': 'complete', 'run_signature': run_signature,
                    'elapsed_seconds': time.monotonic() - began, 'metrics': task_metrics,
                    'file_sha256': {str(p.relative_to(folder)): sha(p) for p in artifacts}})
                records.extend(task_metrics)
                atomic_write(folder / 'metrics_per_fold.csv', pd.DataFrame(records).to_csv(index=False).encode())
                LOG.info('[%02d/10] DONE model=%s %s elapsed=%.1fs total=%.1fs',
                         count, name, tag, time.monotonic()-began, time.monotonic()-started)
        assert len(records) == 30
        atomic_write(folder / 'metrics_per_fold.csv', pd.DataFrame(records).to_csv(index=False).encode())
        verify_inputs()
        from reporting import write_model_summary
        write_model_summary(folder)
        dump(folder / 'completion.json', {'status': 'complete', 'model': name, 'training_tasks': 10,
             'metric_rows': 30, 'run_signature': run_signature, 'elapsed_this_invocation_seconds': time.monotonic()-started,
             'inputs_unchanged': True, 'aggregate_statistics_generated': True})
        LOG.info('ALL 10 TASKS COMPLETE: %s. Per-fold metrics and five-fold mean/std saved.', name)


def smoke():
    rng = np.random.default_rng(42)
    x = np.concatenate([rng.binomial(1, .02, (64, 6144)), rng.normal(size=(64, 2))], axis=1).astype(np.float32)
    y = x[:, -1] * 2 + rng.normal(size=64)
    outcomes = []
    with tempfile.TemporaryDirectory() as temp:
        for name in MODELS:
            model = make_model(name, 2); model.fit(model_input(x[:48], name), y[:48])
            prediction = np.asarray(model.predict(model_input(x, name)))
            assert np.isfinite(prediction).all()
            path = Path(temp) / (name + '.joblib'); joblib.dump(model, path)
            assert np.allclose(joblib.load(path).predict(model_input(x, name)), prediction, rtol=0, atol=1e-12)
            if name == 'SVR':
                scaler = model.named_steps['preprocessing'].named_transformers_['numeric']
                assert np.allclose(scaler.mean_, x[:48, -2:].mean(axis=0, dtype=np.float64))
                transformed = model.named_steps['preprocessing'].transform(x)
                assert np.array_equal(transformed[:, :6144], x[:, :6144])
            outcomes.append({'model': name, 'fit_predict_save_load_passed': True})
            LOG.info('Synthetic functional check passed: %s', name)
    dump(HERE / 'checks/smoke_check_ml.json', {'all_checks_passed': True, 'samples': 64, 'features': 6146,
         'models': outcomes, 'actual_dataset_training_performed': False, 'versions': versions()})


def preflight_launch(threads, resume):
    manifest = verify_inputs()
    locks = HERE / 'locks'; locks.mkdir(exist_ok=True)
    for name in MODELS:
        with (locks / (name + '.lock')).open('a') as lock:
            try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError: raise RuntimeError(name + ' is already running; do not launch again.')
        folder = ROOT / 'runs/baselines' / name
        _, expected = signature(name, threads, manifest)
        if folder.exists():
            if not resume: raise FileExistsError('Results exist for ' + name + '; use --resume explicitly.')
            actual = json.loads((folder / 'run_config.json').read_text())['run_signature']
            if actual != expected: raise RuntimeError('Resume signature mismatch: ' + name)
    LOG.info('All five workers passed launch checks')


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'train', 'smoke', 'preflight'])
    parser.add_argument('--model', choices=MODELS)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.threads < 1: parser.error('--threads must be positive')
    if args.command == 'prepare': prepare()
    elif args.command == 'smoke': smoke()
    elif args.command == 'preflight': preflight_launch(args.threads, args.resume)
    elif args.command == 'train':
        if not args.model: parser.error('train requires --model')
        train(args.model, args.threads, args.resume)
