"""Validation-only fitting of the final CoCrySol and matched ablations in both splits."""
import argparse
import csv
from datetime import datetime
import fcntl
import json
import logging
import math
import os
from pathlib import Path
import tempfile
import time
from zoneinfo import ZoneInfo

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
if __name__ == '__main__':
    os.environ['TMPDIR'] = '/tmp'
    tempfile.tempdir = '/tmp'
    print('[startup] Loading PyTorch/PyG; shared filesystem imports may take a while.', flush=True)

import numpy as np
import torch
from torch import nn

from .dataset import load_data, split_indices, fit_numeric_scaler, make_loader
from .model import AblationAFP, SOURCE_ENCODER_MODULE_PATH
from .preparation import ROOT, INPUT_DIR
from .runtime import (METRICS, sha, dump, csv_write, save_checkpoint, seed_all,
                     get_rng, set_rng, metrics, shutdown_loader)

BASE = Path(__file__).resolve().parent
METHODS = ['API', 'random']


def forward(model, batch, device):
    return model(batch['a'].to(device, non_blocking=True), batch['b'].to(device, non_blocking=True),
                 batch['solvent_fp'].to(device, non_blocking=True),
                 batch['numeric'].to(device, non_blocking=True))


@torch.no_grad()
def evaluate(model, loader, device, y):
    model.eval()
    ids, predictions = [], []
    for batch in loader:
        ids.append(batch['row_index'].numpy().copy())
        predictions.append(forward(model, batch, device).detach().cpu().numpy())
    ids, predictions = np.concatenate(ids), np.concatenate(predictions).astype(np.float64)
    return metrics(y[ids], predictions), ids, predictions


def common_signature(config):
    files = ['training.py','model.py','base_model.py','dataset.py','preparation.py','runtime.py']
    return {'config': config, 'input_manifest_sha256': sha(INPUT_DIR / 'manifest.json'),
            'script_sha256': {name: sha(BASE / name) for name in files},
            'source_encoder_code_sha256': sha(SOURCE_ENCODER_MODULE_PATH)}


def verify_completed(directory, signature):
    complete = directory / 'completion.json'
    if not complete.exists():
        return None
    result = json.loads(complete.read_text(encoding='utf-8'))
    if result['signature'] != signature:
        raise RuntimeError('Completed fold has different inputs/configuration/code: ' + str(directory))
    if not result.get('all_checks_passed'):
        raise RuntimeError('Invalid completion marker: ' + str(directory))
    for name, checksum in result['output_sha256'].items():
        if sha(directory / name) != checksum:
            raise RuntimeError('Completed fold artifact changed: ' + str(directory / name))
    return result


def train_fold(material, config, method, fold, directory, device, resume, common):
    directory.mkdir(parents=True, exist_ok=True)
    seed = config['seed'] + fold
    signature = {'common': common, 'method': method, 'fold': fold, 'seed': seed}
    completed = verify_completed(directory, signature)
    if completed is not None:
        logging.info('SKIP verified completed %s fold=%s', method, fold)
        return completed['metrics']
    fold_manifest = directory / 'fold_manifest.json'
    if fold_manifest.exists():
        previous = json.loads(fold_manifest.read_text(encoding='utf-8'))
        if previous['signature'] != signature:
            raise RuntimeError('Unfinished fold has a different signature: ' + str(directory))
        if not resume:
            raise RuntimeError('Unfinished fold exists; use --resume: ' + str(directory))
    seed_all(seed, config['torch_threads'])
    parts = split_indices(material, method, fold)
    scaler = fit_numeric_scaler(material, parts['train'], config['numeric_columns'])
    manifest = material['manifest']
    model = AblationAFP(config)
    if model.use_pretraining:
        source_info = {'loaded': True, **model.load_pretrained_encoder(
            ROOT / manifest['pretrained_encoder'], manifest['pretrained_encoder_sha256'])}
    else:
        source_info = {'loaded': False, 'initialization': 'random', 'path': None,
                       'finetune_mode': config['finetune_mode']}
        assert config['finetune_mode'] == 'full' and all(p.requires_grad for p in model.encoder.parameters())
    initial_encoder = {k: v.detach().cpu().clone() for k,v in model.encoder.state_dict().items()}
    model.to(device)
    encoder_ids = {id(p) for p in model.encoder.parameters()}
    encoder_parameters = [p for p in model.encoder.parameters() if p.requires_grad]
    new_parameters = [p for p in model.parameters() if id(p) not in encoder_ids and p.requires_grad]
    if not new_parameters:
        raise RuntimeError('New target modules must remain trainable')
    groups = []
    if encoder_parameters:
        groups.append({'params': encoder_parameters, 'lr': config['encoder_learning_rate'], 'name': 'encoder'})
    groups.append({'params': new_parameters, 'lr': config['new_learning_rate'], 'name': 'new_modules'})
    optimizer = torch.optim.AdamW(groups, weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
        factor=config['scheduler_factor'], patience=config['scheduler_patience'], min_lr=config['min_learning_rate'])
    generator = torch.Generator().manual_seed(seed)
    train_loader = make_loader(material, parts['train'], scaler, config['batch_size'], True,
                               config['num_workers'], generator=generator, device=device)
    val_loader = make_loader(material, parts['val'], scaler, config['batch_size'], False,
                             config['num_workers'], device=device)
    start_epoch, best_epoch, stale, elapsed_before = 1, 0, 0, 0.
    best_val, significant_reference, history = float('inf'), float('inf'), []
    last_path, best_path = directory / 'last_checkpoint.pt', directory / 'best_model.pt'
    if fold_manifest.exists() and resume and last_path.exists():
        state = torch.load(last_path, map_location='cpu', weights_only=True)
        if state['signature'] != signature:
            raise RuntimeError('Resume checkpoint signature mismatch')
        model.load_state_dict(state['model_state_dict'], strict=True)
        optimizer.load_state_dict(state['optimizer_state_dict'])
        scheduler.load_state_dict(state['scheduler_state_dict'])
        generator.set_state(state['loader_generator_state'])
        set_rng(state['rng_state'])
        start_epoch, best_epoch = state['epoch'] + 1, state['best_epoch']
        best_val, stale = state['best_validation_RMSE'], state['stale_epochs']
        significant_reference, history = state['significant_reference'], state['history']
        elapsed_before = state['elapsed_seconds']
        if history:
            csv_write(directory / 'history.csv', history)
        logging.info('RESUME %s fold=%s from epoch=%s, best=%s@%.5f', method, fold, start_epoch, best_epoch, best_val)
    else:
        if fold_manifest.exists():
            logging.info('No committed epoch checkpoint; restarting unfinished %s fold=%s', method, fold)
        dump(fold_manifest, {'signature': signature, 'pretrained_encoder': source_info,
             'architecture': model.architecture_config(), 'split_counts': {s: len(i) for s, i in parts.items()},
             'finetune_mode': config['finetune_mode'], 'target_column': 'logS_A',
             'encoder_trainable_parameters': sum(p.numel() for p in encoder_parameters),
             'variant': config['variant'], 'test_evaluated_during_fitting': False,
             'created_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()})
        dump(directory / 'feature_scalers.json', {**scaler, 'columns': config['numeric_columns'], 'fit_split': 'train'})
    if json.loads((directory / 'feature_scalers.json').read_text()) != {**scaler, 'columns': config['numeric_columns'], 'fit_split': 'train'}:
        raise RuntimeError('Fold numeric scaler differs from current training indices')
    logging.info('START %s fold=%s train=%s val=%s test=%s seed=%s batch=%s source_epoch=%s',
                 method, fold, len(parts['train']), len(parts['val']), len(parts['test']), seed,
                 config['batch_size'], manifest['pretraining_best_epoch'] if model.use_pretraining else 'none (scratch)')
    started, stopped_early = time.monotonic(), False
    try:
        for epoch in range(start_epoch, config['max_epochs'] + 1):
            if stale >= config['early_stopping_patience']:
                stopped_early = True
                break
            epoch_start = time.monotonic()
            model.train()
            total, count = 0., 0
            rates = [float(group['lr']) for group in optimizer.param_groups]
            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                prediction = forward(model, batch, device)
                target = batch['target'].to(device, non_blocking=True)
                loss = nn.functional.mse_loss(prediction, target)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError(f'Nonfinite loss in {method} fold={fold} epoch={epoch}')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip_norm'], error_if_nonfinite=True)
                optimizer.step()
                n = len(target)
                total += float(loss.detach().cpu()) * n
                count += n
            val_values, _, _ = evaluate(model, val_loader, device, material['arrays']['y'])
            score = val_values['RMSE']
            improved = score < best_val
            if improved:
                best_val, best_epoch = score, epoch
                save_checkpoint(best_path, {'format_version': 1, 'model': 'AFP_Ablation',
                    'architecture': model.architecture_config(), 'model_state_dict': model.state_dict(),
                    'signature': signature, 'epoch': epoch, 'validation_metrics': val_values,
                    'feature_scalers': {**scaler, 'columns': config['numeric_columns']},
                    'target_column': 'logS_A', 'target_standardized': False,
                    'pretrained_encoder': source_info, 'attention_export_is_posthoc': True})
            if score < significant_reference - config['early_stopping_min_delta']:
                significant_reference, stale = score, 0
            else:
                stale += 1
            scheduler.step(score)
            seconds = time.monotonic() - epoch_start
            elapsed = elapsed_before + time.monotonic() - started
            history.append({'epoch': epoch, 'encoder_learning_rate': rates[0] if encoder_parameters else None, 'new_learning_rate': rates[-1],
                'train_batch_MSE': total / count, 'train_batch_RMSE': math.sqrt(total / count),
                **{'val_' + k: v for k, v in val_values.items()}, 'best_epoch': best_epoch,
                'best_val_RMSE': best_val, 'stale_epochs': stale, 'epoch_seconds': seconds, 'elapsed_seconds': elapsed})
            save_checkpoint(last_path, {'signature': signature, 'epoch': epoch,
                'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(), 'rng_state': get_rng(),
                'loader_generator_state': generator.get_state(), 'best_validation_RMSE': best_val,
                'best_epoch': best_epoch, 'significant_reference': significant_reference,
                'stale_epochs': stale, 'elapsed_seconds': elapsed, 'history': history})
            csv_write(directory / 'history.csv', history)
            logging.info('%s fold=%s epoch=%s/%s train_batch_RMSE=%.5f val_RMSE=%.5f best=%.5f@%s stale=%s/%s %.1fs%s',
                         method, fold, epoch, config['max_epochs'], math.sqrt(total / count), score, best_val,
                         best_epoch, stale, config['early_stopping_patience'], seconds, ' [BEST]' if improved else '')
            if stale >= config['early_stopping_patience']:
                stopped_early = True
                break
    finally:
        shutdown_loader(train_loader)
        shutdown_loader(val_loader)
    best = torch.load(best_path, map_location='cpu', weights_only=True)
    if best['signature'] != signature:
        raise RuntimeError('Best checkpoint signature mismatch')
    model.load_state_dict(best['model_state_dict'], strict=True)
    changed = sum(not torch.equal(v.detach().cpu(), initial_encoder[k]) for k,v in model.encoder.state_dict().items())
    if config['finetune_mode'] == 'frozen' and changed:
        raise RuntimeError('Frozen AFP weights changed during fitting')
    y = material['arrays']['y']
    prediction = np.full(len(y), np.nan, dtype=np.float64)
    labels = np.empty(len(y), dtype=object)
    results = []
    # Every candidate is evaluated on TRAIN/VAL ONLY. Test inference is deferred
    # until run_experiment.py finishes all requested ablation fits.
    for split in ('train', 'val'):
        indices = parts[split]
        loader = make_loader(material, indices, scaler, config['batch_size'], False,
                             config['num_workers'], device=device)
        try:
            values, row_ids, pred = evaluate(model, loader, device, y)
        finally:
            shutdown_loader(loader)
        prediction[row_ids], labels[row_ids] = pred, split
        results.append({'method': method, 'variant': config['variant'], 'fold': fold, 'split': split, 'n_rows': len(indices),
                        'seed': seed, 'best_epoch': best['epoch'], 'trained_epochs': history[-1]['epoch'], **values})
        logging.info('%s fold=%s BEST %s: %s', method, fold, split, json.dumps(values))
    observed_val = next(item['RMSE'] for item in results if item['split'] == 'val')
    if not np.isclose(observed_val, best['validation_metrics']['RMSE'], rtol=1e-5, atol=1e-6):
        raise RuntimeError('Reloaded best model validation score differs')
    covered = np.concatenate([parts['train'], parts['val']])
    if (not np.isfinite(prediction[covered]).all() or
            not np.isnan(prediction[parts['test']]).all() or
            set(labels[covered]) != {'train', 'val'}):
        raise RuntimeError('Candidate predictions must cover train/val and exclude test')
    csv_write(directory / 'metrics.csv', results)
    with (INPUT_DIR / 'records.csv').open(newline='', encoding='utf-8-sig') as handle:
        records = list(csv.DictReader(handle))
    if len(records) != len(y):
        raise RuntimeError('Prepared record count changed')
    csv_write(directory / 'predictions_train_val.csv', [
        {**record, 'split': str(labels[i]), 'y_true': float(y[i]), 'y_pred': float(prediction[i]),
         'residual_pred_minus_true': float(prediction[i] - y[i])}
        for i, record in enumerate(records) if np.isfinite(prediction[i])])
    outputs = ['best_model.pt', 'last_checkpoint.pt', 'history.csv', 'metrics.csv',
               'predictions_train_val.csv', 'feature_scalers.json', 'fold_manifest.json']
    completion = {'all_checks_passed': True, 'signature': signature, 'method': method, 'fold': fold,
        'best_epoch': best['epoch'], 'best_validation_RMSE': best['validation_metrics']['RMSE'],
        'trained_epochs': history[-1]['epoch'], 'stopped_early': stopped_early,
        'elapsed_seconds': elapsed_before + time.monotonic() - started,
        'metrics': results, 'test_evaluated': False, 'AFP_changed_tensors': changed,
        'AFP_trainable_parameters': sum(p.numel() for p in model.encoder.parameters() if p.requires_grad),
        'pretrained_weights_loaded': source_info['loaded'],
        'completed_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'output_sha256': {name: sha(directory / name) for name in outputs}}
    dump(directory / 'completion.json', completion)
    del model, optimizer, scheduler, best
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return results

