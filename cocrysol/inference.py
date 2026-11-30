"""Five fixed API-trained models, each using its own saved training scaler."""
import json
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch
from .model import CoCrySol
from . import features
from .paths import ROOT, INPUT_COLUMNS, NUMERIC_COLUMNS

def validate_inputs(frame):
    missing = set(INPUT_COLUMNS) - set(frame)
    if missing:
        raise ValueError('Missing input columns: ' + ', '.join(sorted(missing)))
    data = frame[INPUT_COLUMNS].copy()
    for column in INPUT_COLUMNS[:3]:
        for i, value in enumerate(data[column]):
            try:
                data.loc[data.index[i], column] = features.canonical(value)
            except Exception as exc:
                raise ValueError(f'Input CSV row {i+2}, {column}: {exc}') from exc
    for column in INPUT_COLUMNS[3:]:
        converted=[]
        for i,value in enumerate(data[column]):
            try:number=float(value)
            except (ValueError,TypeError) as exc:
                raise ValueError(f'Input CSV row {i+2}, {column}: expected a number') from exc
            if not np.isfinite(number):raise ValueError(f'Input CSV row {i+2}, {column}: expected a finite number')
            if column=='A_B_Ratio' and number<=0:raise ValueError(f'Input CSV row {i+2}: A_B_Ratio must be positive')
            if column=='Temp_C' and number<=-273.15:raise ValueError(f'Input CSV row {i+2}: Temp_C must exceed -273.15')
            converted.append(number)
        data[column] = converted
    if not np.isfinite(data[INPUT_COLUMNS[3:]].to_numpy()).all():
        raise ValueError('Ratio and temperature must be finite numbers')
    if (data.A_B_Ratio <= 0).any() or (data.Temp_C <= -273.15).any():
        raise ValueError('Ratio must be positive; temperature must exceed -273.15 degrees C')
    return data.reset_index(drop=True)

def make_material(data, monomer):
    molecules = sorted(set(data.A_SMILES) | set(data.B_SMILES))
    graphs = {s: features.as_pyg(features.graph(s)) for s in molecules}
    solvents = sorted(set(data.Solvent_SMILES))
    fps = features.fingerprints(solvents, features.FP_PARAMS)
    lookup = dict(zip(solvents, fps))
    numbers = np.column_stack([data.A_B_Ratio, data.Temp_C, monomer[:, 0], monomer[:, 1]]).astype(np.float64)
    return dict(a=[graphs[s] for s in data.A_SMILES], b=[graphs[s] for s in data.B_SMILES],
                fp=np.stack([lookup[s] for s in data.Solvent_SMILES]).astype(np.float32), numeric=numbers)

@torch.inference_mode()
def predict_material(material, checkpoint_dir, device='cpu', batch_size=64, attention=False):
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; use --device cpu')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    predictions, maps = [], []
    for fold in range(1, 6):
        path = checkpoint_dir / f'fold_{fold}.pt'
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if checkpoint.get('fold') != fold or checkpoint.get('training_split') != 'API':
            raise ValueError('Expected an API-trained checkpoint: ' + str(path))
        config = checkpoint['architecture']
        if config['variant'] != 'P0' or config['finetune_mode'] != 'frozen':
            raise ValueError('The public predictor expects the complete frozen-AFP CoCrySol')
        scaler = checkpoint['feature_scalers']
        if scaler['columns'] != NUMERIC_COLUMNS:
            raise ValueError('Checkpoint numeric column order differs')
        model = CoCrySol(config).to(device).eval()
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        scaled = ((material['numeric'] - np.asarray(scaler['mean'])) / np.asarray(scaler['scale'])).astype(np.float32)
        out, fold_maps = [], []
        for start in range(0, len(scaled), batch_size):
            stop = min(len(scaled), start + batch_size)
            a = Batch.from_data_list(material['a'][start:stop]).to(device)
            b = Batch.from_data_list(material['b'][start:stop]).to(device)
            args = (a, b, torch.from_numpy(material['fp'][start:stop]).to(device),
                    torch.from_numpy(scaled[start:stop]).to(device))
            result = model(*args, return_attention=attention)
            if attention:
                result, weights = result
                for i in range(stop-start):
                    fold_maps.append({role: weights[f'alpha_{role}'][weights[f'ptr_{role}'][i]:weights[f'ptr_{role}'][i+1]].cpu().numpy()
                                      for role in ['A', 'B']})
            out.append(result.cpu().numpy().astype(np.float64))
        predictions.append(np.concatenate(out))
        maps.append(fold_maps)
        del model
    matrix = np.stack(predictions, axis=1)
    if not np.isfinite(matrix).all():
        raise RuntimeError('A model produced nonfinite predictions')
    return matrix, maps

def predict_frame(frame, monomer, checkpoint_dir=None, device='cpu', batch_size=64, attention=False):
    data = validate_inputs(frame)
    monomer = np.asarray(monomer, dtype=np.float64)
    if monomer.shape != (len(data), 2) or not np.isfinite(monomer).all():
        raise ValueError('Expected two finite monomer logS values per input row')
    if batch_size < 1:
        raise ValueError('Batch size must be positive')
    material = make_material(data, monomer)
    return predict_material(material, checkpoint_dir or ROOT/'checkpoints', device, batch_size, attention)
