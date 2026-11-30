"""One fixed-configuration single-solute AFP pretraining run, selected by val RMSE."""
import argparse
import csv
from datetime import datetime
import fcntl
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import tempfile
import time
from zoneinfo import ZoneInfo

if __name__ == '__main__':
    # Multiprocessing IPC uses node-local temporary storage, not the NFS TMPDIR.
    os.environ['TMPDIR'] = '/tmp'
    tempfile.tempdir = '/tmp'
    print('[startup] Loading PyTorch/PyG and scientific packages; shared filesystem imports may take a while.', flush=True)

import numpy as np
from scipy.stats import pearsonr, spearmanr
import torch
from torch import nn

from .pretrain_data import load_data, make_loader
from .pretraining_model import SingleSolubilityAFP

BASE = Path(__file__).resolve().parent
from .pretraining_inputs import PRETRAIN_INPUTS
METRICS = ['RMSE', 'MAE', 'R2', 'Pearson', 'Spearman']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    with tempfile.NamedTemporaryFile('w', dir=path.parent, encoding='utf-8', delete=False) as handle:
        temp = Path(handle.name)
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
    os.replace(temp, path)


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    return value


def save_checkpoint(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        torch.save(cpu_tree(value), temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def configure_randomness(seed, threads):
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


def rng_state():
    state = np.random.get_state()
    return {'python': random.getstate(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            'numpy': {'name': state[0], 'keys': torch.tensor(state[1].astype(np.int64)),
                      'position': state[2], 'has_gauss': state[3], 'cached_gaussian': state[4]}}


def restore_rng(state):
    random.setstate(state['python'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])
    n = state['numpy']
    np.random.set_state((n['name'], n['keys'].numpy().astype(np.uint32),
                         n['position'], n['has_gauss'], n['cached_gaussian']))


def metric_values(y, prediction):
    y, prediction = np.asarray(y, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    if y.shape != prediction.shape or y.ndim != 1 or len(y) == 0:
        raise ValueError('Prediction shape mismatch')
    if not np.isfinite(y).all() or not np.isfinite(prediction).all():
        raise ValueError('Nonfinite labels or predictions')
    error = prediction - y
    variance = np.square(y - y.mean()).sum()
    result = {'RMSE': float(np.sqrt(np.square(error).mean())),
              'MAE': float(np.abs(error).mean()),
              'R2': float(1 - np.square(error).sum() / variance) if variance > 0 else None,
              'Pearson': float(pearsonr(y, prediction).statistic) if len(y) > 1 and np.std(y) > 0 and np.std(prediction) > 0 else None,
              'Spearman': float(spearmanr(y, prediction).statistic) if len(y) > 1 and np.std(y) > 0 and np.std(prediction) > 0 else None}
    return {key: value if value is None or math.isfinite(value) else None for key, value in result.items()}


def move_batch(batch, device):
    return (batch['graph'].to(device, non_blocking=True),
            batch['solvent_fp'].to(device, non_blocking=True),
            batch['temperature'].to(device, non_blocking=True))


def shutdown_loader(loader):
    iterator = getattr(loader, '_iterator', None)
    if iterator is not None:
        iterator._shutdown_workers()
        loader._iterator = None


@torch.no_grad()
def evaluate(model, loader, device, labels):
    model.eval()
    ids, predictions = [], []
    for batch in loader:
        ids.append(batch['row_index'].numpy().copy())
        predictions.append(model(*move_batch(batch, device)).detach().cpu().numpy())
    ids, predictions = np.concatenate(ids), np.concatenate(predictions).astype(np.float64)
    return metric_values(labels[ids], predictions), ids, predictions


def write_history(path, rows):
    with tempfile.NamedTemporaryFile('w', dir=path.parent, newline='', encoding='utf-8-sig', delete=False) as handle:
        temp = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def export_encoders(model, directory, config, best, provenance):
    metadata = {'format_version': 1, 'task': 'single_solute_solubility',
                'target_column': 'LogS(mol/L)', 'architecture': model.architecture_config(),
                'node_dim': 177, 'edge_dim': 30, 'best_epoch': best['epoch'],
                'validation_metrics': best['validation_metrics'], 'provenance': provenance}
    save_checkpoint(directory / 'afp_encoder_full.pt', {
        **metadata, 'state_dict': model.encoder.state_dict(),
        'key_namespace': 'AFPEncoder.state_dict(): native.*',
        'contains_molecule_readout': True})
    save_checkpoint(directory / 'afp_encoder_atoms.pt', {
        **metadata, 'state_dict': model.atom_encoder_state_dict(),
        'key_namespace': 'AttentiveFP internal atomic modules; no native. prefix',
        'contains_molecule_readout': False})


def write_report(directory, config, best, metrics, elapsed):
    text=['# Single-solute AFP pretraining', '', f'Best epoch: {best["epoch"]}; selected by validation RMSE only.', '',
          '| Split | n | RMSE | MAE | R2 | Pearson | Spearman |', '|---|---:|---:|---:|---:|---:|---:|']
    for row in metrics:
        values=[row['split'],str(row['n_rows'])]+['NA' if row[k] is None else f"{row[k]:.5f}" for k in METRICS]
        text.append('| '+' | '.join(values)+' |')
    (directory/'REPORT.md').write_text('\n'.join(text)+'\n')


def _run_training(config, output, device_name, resume):
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'completion.json').exists():
        print('This run is already complete: ' + str(output / 'REPORT.md'), flush=True)
        return
    signature = {
        'config': config,
        'input_manifest_sha256': sha(PRETRAIN_INPUTS / 'manifest.json'),
        'script_sha256': {name: sha(BASE / name) for name in ['pretraining.py', 'pretraining_model.py', 'pretrain_data.py', 'pretraining_inputs.py']}}
    manifest_path = output / 'run_manifest.json'
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding='utf-8'))
        if old['signature'] != signature:
            raise RuntimeError('Configuration, prepared inputs or training code changed; use a new run directory')
        if not resume:
            raise RuntimeError('An unfinished run exists. Use --resume to continue it')
    elif resume:
        raise FileNotFoundError('No existing run to resume: ' + str(output))
    device = torch.device(device_name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; use the cocrystal_gnn environment on the GPU node')
    configure_randomness(config['seed'], config['torch_threads'])
    logging.info('Loading and verifying fixed structural features and source split')
    material = load_data(PRETRAIN_INPUTS)
    arrays = material['arrays']
    model = SingleSolubilityAFP(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=config['scheduler_factor'], patience=config['scheduler_patience'],
        min_lr=config['min_learning_rate'])
    generator = torch.Generator().manual_seed(config['seed'])
    train_loader = make_loader(material, arrays['train_idx'], config['batch_size'], True,
                               config['num_workers'], generator=generator, device=device)
    val_loader = make_loader(material, arrays['val_idx'], config['batch_size'], False,
                             config['num_workers'], device=device)
    provenance = {'input_manifest_sha256': signature['input_manifest_sha256'],
                  'source_sha256': material['manifest']['source_sha256'],
                  'feature_schema_sha256': material['manifest']['feature_schema_sha256'],
                  'script_sha256': signature['script_sha256'], 'versions': material['manifest']['versions']}
    started = time.monotonic()
    elapsed_before, history = 0., []
    best_val, best_epoch, significant_reference, stale, start_epoch = float('inf'), 0, float('inf'), 0, 1
    last_path, best_path = output / 'last_checkpoint.pt', output / 'best_model.pt'
    if resume:
        checkpoint = torch.load(last_path, map_location='cpu', weights_only=True)
        if checkpoint['signature'] != signature:
            raise RuntimeError('Resume checkpoint signature mismatch')
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        generator.set_state(checkpoint['loader_generator_state'])
        restore_rng(checkpoint['rng_state'])
        best_val, best_epoch = checkpoint['best_validation_RMSE'], checkpoint['best_epoch']
        significant_reference, stale = checkpoint['significant_reference'], checkpoint['stale_epochs']
        start_epoch, elapsed_before = checkpoint['epoch'] + 1, checkpoint['elapsed_seconds']
        history = checkpoint['history']
        if history:
            write_history(output / 'history.csv', history)
        logging.info('RESUMED epoch=%s; best epoch=%s val_RMSE=%.6f', start_epoch, best_epoch, best_val)
    else:
        dump(manifest_path, {'signature': signature,
             'created_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
             'device': str(device), 'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'),
             'GPU_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
             'model_parameters': sum(p.numel() for p in model.parameters()), 'provenance': provenance})
        dump(output / 'config.json', config)
        dump(output / 'temperature_scaler.json', material['scaler'])
    logging.info('GPU visibility=%s; logical device=%s; name=%s; precision=FP32; batch_size=%s',
                 os.environ.get('CUDA_VISIBLE_DEVICES'), device,
                 torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU', config['batch_size'])
    logging.info('Train=%s val=%s test=%s; epochs<=%s; train_batches/epoch=%s; source target=LogS(mol/L)',
                 len(arrays['train_idx']), len(arrays['val_idx']), len(arrays['test_idx']),
                 config['max_epochs'], len(train_loader))
    loss_function = nn.MSELoss()
    stopped_early = False
    for epoch in range(start_epoch, config['max_epochs'] + 1):
        if stale >= config['early_stopping_patience']:
            stopped_early = True
            break
        model.train()
        epoch_start = time.monotonic()
        total_loss, total_rows = 0., 0
        learning_rate = float(optimizer.param_groups[0]['lr'])
        for batch_number, batch in enumerate(train_loader, 1):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(*move_batch(batch, device))
            target = batch['target'].to(device, non_blocking=True)
            loss = loss_function(prediction, target)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f'Nonfinite training loss at epoch={epoch} batch={batch_number}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip_norm'], error_if_nonfinite=True)
            optimizer.step()
            n = len(target)
            total_loss += float(loss.detach().cpu()) * n
            total_rows += n
            if batch_number % config['log_every_batches'] == 0 or batch_number == len(train_loader):
                logging.info('Epoch %s/%s train batch %s/%s train_batch_RMSE=%.5f',
                             epoch, config['max_epochs'], batch_number, len(train_loader), math.sqrt(total_loss / total_rows))
        val_metrics, _, _ = evaluate(model, val_loader, device, arrays['y'])
        val_rmse = val_metrics['RMSE']
        is_best = val_rmse < best_val
        if is_best:
            best_val, best_epoch = val_rmse, epoch
            save_checkpoint(best_path, {'format_version': 1, 'task': 'single_solute_solubility',
                'target_column': 'LogS(mol/L)', 'epoch': epoch,
                'architecture': model.architecture_config(), 'model_state_dict': model.state_dict(),
                'validation_metrics': val_metrics, 'temperature_scaler': material['scaler'],
                'provenance': provenance, 'signature': signature})
        if val_rmse < significant_reference - config['early_stopping_min_delta']:
            significant_reference, stale = val_rmse, 0
        else:
            stale += 1
        scheduler.step(val_rmse)
        seconds = time.monotonic() - epoch_start
        elapsed = elapsed_before + time.monotonic() - started
        history.append({'epoch': epoch, 'learning_rate': learning_rate,
                        'train_batch_MSE': total_loss / total_rows,
                        'train_batch_RMSE': math.sqrt(total_loss / total_rows),
                        **{'val_' + k: v for k, v in val_metrics.items()},
                        'best_epoch': best_epoch, 'best_val_RMSE': best_val, 'stale_epochs': stale,
                        'epoch_seconds': seconds, 'elapsed_seconds': elapsed})
        save_checkpoint(last_path, {'format_version': 1, 'signature': signature,
            'epoch': epoch, 'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(), 'scheduler_state_dict': scheduler.state_dict(),
            'rng_state': rng_state(), 'loader_generator_state': generator.get_state(),
            'best_validation_RMSE': best_val, 'best_epoch': best_epoch,
            'significant_reference': significant_reference, 'stale_epochs': stale,
            'elapsed_seconds': elapsed, 'history': history})
        write_history(output / 'history.csv', history)
        logging.info('Epoch %s/%s DONE %.1fs train_batch_RMSE=%.5f val_RMSE=%.5f val_MAE=%.5f best_epoch=%s best_RMSE=%.5f stale=%s/%s%s',
                     epoch, config['max_epochs'], seconds, math.sqrt(total_loss / total_rows), val_rmse,
                     val_metrics['MAE'], best_epoch, best_val, stale,
                     config['early_stopping_patience'], ' [BEST]' if is_best else '')
        if stale >= config['early_stopping_patience']:
            stopped_early = True
            logging.info('Early stopping triggered')
            break
    best = torch.load(best_path, map_location='cpu', weights_only=True)
    if best['signature'] != signature:
        raise RuntimeError('Best checkpoint signature mismatch')
    model.load_state_dict(best['model_state_dict'], strict=True)
    model.eval()
    shutdown_loader(train_loader)
    shutdown_loader(val_loader)
    export_encoders(model, output, config, best, provenance)
    predictions_dir = output / 'predictions'
    predictions_dir.mkdir(exist_ok=True)
    results = []
    # Test is evaluated here, after selection; it is never visited in the epoch loop.
    for split in ['train', 'val', 'test']:
        loader = make_loader(material, arrays[split + '_idx'], config['batch_size'], False,
                             config['num_workers'], device=device)
        values, ids, prediction = evaluate(model, loader, device, arrays['y'])
        results.append({'split': split, 'n_rows': len(ids), **values})
        order = np.argsort(ids)
        with (predictions_dir / (split + '.csv')).open('w', newline='', encoding='utf-8-sig') as handle:
            writer = csv.writer(handle)
            writer.writerow(['row_index', 'split', 'observed_LogS_mol_L', 'predicted_LogS_mol_L', 'prediction_minus_observed'])
            writer.writerows([int(ids[i]), split, float(arrays['y'][ids[i]]), float(prediction[i]),
                              float(prediction[i] - arrays['y'][ids[i]])] for i in order)
        logging.info('BEST MODEL %s: %s', split, json.dumps(values, ensure_ascii=False))
        shutdown_loader(loader)
        del loader
    write_history(output / 'metrics.csv', results)
    elapsed = elapsed_before + time.monotonic() - started
    write_report(output, config, best, results, elapsed)
    names = ['best_model.pt', 'last_checkpoint.pt', 'afp_encoder_full.pt', 'afp_encoder_atoms.pt',
             'history.csv', 'metrics.csv', 'REPORT.md']
    dump(output / 'completion.json', {
        'completed_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'all_training_steps_complete': True, 'best_epoch': best['epoch'],
        'best_validation_RMSE': best['validation_metrics']['RMSE'],
        'trained_epochs': history[-1]['epoch'], 'stopped_early': stopped_early,
        'elapsed_seconds': elapsed, 'metrics': results, 'provenance': provenance,
        'output_sha256': {name: sha(output / name) for name in names},
        'predictions_sha256': {s: sha(predictions_dir / (s + '.csv')) for s in ['train', 'val', 'test']}})
    logging.info('PRETRAINING COMPLETE. Best epoch=%s; elapsed=%.2fh; report=%s', best['epoch'], elapsed / 3600, output / 'REPORT.md')


def run(config, output, device_name, resume):
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'train.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('This pretraining output already has an active worker')
        lock.seek(0)
        lock.truncate()
        lock.write(str(os.getpid()) + '\n')
        lock.flush()
        return _run_training(config, output, device_name, resume)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=BASE / 'config.json')
    parser.add_argument('--output', type=Path, default=BASE / 'run')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    config = json.loads(args.config.read_text(encoding='utf-8'))
    if config['precision'] != 'float32':
        raise ValueError('This fixed pretraining configuration uses float32')
    run(config, args.output.resolve(), args.device, args.resume)
