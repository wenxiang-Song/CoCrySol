"""Subprocess entry point, executed inside the separate Fusion Cycle environment."""
import argparse
import importlib.metadata
import json
import logging
import os
import sys
import warnings
from pathlib import Path

def run(args):
    if args.device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import numpy as np
    import pandas as pd
    import torch
    torch.set_num_threads(4)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if args.device.startswith('cuda'):
        torch.cuda.set_device(torch.device(args.device));torch.cuda.init()
    sys.path.insert(0, str(args.source))
    import Fusion_Cycle as fc
    if visible is None:os.environ.pop('CUDA_VISIBLE_DEVICES',None)
    else:os.environ['CUDA_VISIBLE_DEVICES']=visible
    fc.device=torch.device(args.device)
    original_loader, original_trainer = fc.data.build_dataloader, fc.pl.Trainer
    def loader(*a,**kw):
        kw.update(batch_size=128,num_workers=0);return original_loader(*a,**kw)
    class QuietTrainer(original_trainer):
        def __init__(self,*a,**kw):
            kw.update(logger=False,enable_progress_bar=False,enable_model_summary=False,
                      accelerator='gpu' if args.device.startswith('cuda') else 'cpu',
                      devices=[torch.device(args.device).index or 0] if args.device.startswith('cuda') else 1)
            super().__init__(*a,**kw)
    fc.data.build_dataloader=loader;fc.pl.Trainer=QuietTrainer
    logging.getLogger('lightning.pytorch').setLevel(logging.ERROR)
    warnings.filterwarnings('ignore',message='.*does not have many workers.*')
    warnings.filterwarnings('ignore',message='.*srun.*')
    q=pd.read_csv(args.input)
    values=q.rename(columns={'solute_smiles':'solute_smiles_canonical','solvent_smiles':'solvent_smiles_canonical','temperature':'Temperature [K]'})
    os.chdir(args.output.parent)
    prediction=np.asarray(fc.model(N_iteration=10,Num_ensembles=5,thresh=.99,mixture=False).calculate_solubility(values),dtype=float)
    if not np.isfinite(prediction).all():raise RuntimeError('Nonfinite Fusion predictions')
    q['predicted_logS']=prediction;q.to_csv(args.output,index=False)
    Path(str(args.output)+'.versions.json').write_text(json.dumps({k:importlib.metadata.version(k) for k in ['torch','chemprop','lightning','rdkit','numpy','pandas','scikit-learn']},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--device',default='cpu')
    run(p.parse_args())
