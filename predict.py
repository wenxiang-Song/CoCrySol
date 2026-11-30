"""Batch cocrystal solubility prediction from five input columns."""
import argparse
import os
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cpu',help='cpu or cuda:0 (relative to CUDA_VISIBLE_DEVICES)')
    p.add_argument('--checkpoints',type=Path,help='Directory containing fold_1.pt through fold_5.pt')
    p.add_argument('--fusion-python',help='Python executable in the separate Fusion Cycle environment')
    p.add_argument('--fusion-source',type=Path,help='Verified author assets; default .cache/fusioncycle')
    p.add_argument('--cache-dir',type=Path,help='Persistent monomer cache directory')
    p.add_argument('--batch-size',type=int,default=64);p.add_argument('--threads',type=int,default=4)
    a=p.parse_args()
    import numpy as np
    import pandas as pd
    import torch
    from cocrysol.paths import INPUT_COLUMNS,PREDICTION_COLUMNS
    from cocrysol.inference import validate_inputs,predict_frame
    from cocrysol.fusion_cycle import monomer_predictions
    if a.output.resolve()==a.input.resolve():p.error('Use a separate output CSV; input files are not overwritten')
    if a.threads<1 or a.batch_size<1:p.error('Threads and batch size must be positive')
    torch.set_num_threads(a.threads)
    frame=pd.read_csv(a.input,encoding='utf-8-sig')
    data=validate_inputs(frame)
    if not len(data):p.error('Input CSV is empty')
    print(f'Validated {len(data)} rows. Preparing monomer inputs and molecular features.',flush=True)
    monomer=monomer_predictions(data,a.fusion_python,a.fusion_source,a.cache_dir,a.device)
    matrix,_=predict_frame(data,monomer,a.checkpoints.resolve() if a.checkpoints else None,a.device,a.batch_size)
    # Retain the five user-supplied fields and their row order, without labels.
    output=frame[INPUT_COLUMNS].copy()
    for i,c in enumerate(PREDICTION_COLUMNS[:5]):output[c]=matrix[:,i]
    output[PREDICTION_COLUMNS[-1]]=matrix.mean(axis=1)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    output.to_csv(a.output,index=False,encoding='utf-8-sig')
    print(f'Saved {len(output)} predictions to {a.output}. CoCrySol_logS = arithmetic mean of five predicted logS values.',flush=True)

if __name__=='__main__':main()
