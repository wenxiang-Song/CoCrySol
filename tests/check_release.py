"""Check all five released checkpoints against the locked 56-record reference."""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--device',default='cpu')
    p.add_argument('--e2e',action='store_true',help='Also exercise automatic Fusion calculation via predict.py')
    p.add_argument('--fusion-python');a=p.parse_args()
    import numpy as np
    import pandas as pd
    import torch
    from cocrysol.inference import predict_frame,validate_inputs
    from cocrysol.paths import PREDICTION_COLUMNS
    torch.set_num_threads(2)
    inputs=pd.read_csv(ROOT/'tests/fixtures/external_inputs.csv')
    reference=pd.read_csv(ROOT/'tests/fixtures/expected_external.csv').to_numpy()
    original=pd.read_csv(ROOT/'data/external_validation.csv')
    monomer=original[['FusionCycle_logS_A_single','FusionCycle_logS_B_single']].to_numpy()
    values,_=predict_frame(inputs,monomer,device=a.device)
    result=np.column_stack([values,values.mean(axis=1)])
    error=float(np.max(abs(result-reference)))
    assert result.shape==(56,6) and error<1e-4,(result.shape,error)
    # Invalid inputs must be caught before launching the external dependency.
    bad=inputs.iloc[:1].copy();bad.loc[0,'A_B_Ratio']=0
    try:validate_inputs(bad)
    except ValueError:pass
    else:raise AssertionError('A zero ratio was accepted')
    if a.e2e:
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'predictions.csv'
            command=[sys.executable,str(ROOT/'predict.py'),'--input',str(ROOT/'tests/fixtures/external_inputs.csv'),'--output',str(output),'--device',a.device]
            if a.fusion_python:command+=['--fusion-python',a.fusion_python]
            subprocess.run(command,check=True,cwd=directory)
            written=pd.read_csv(output)
            assert written.shape==(56,11) and np.max(abs(written[PREDICTION_COLUMNS].to_numpy()-reference))<1e-4
    print(f'PASS: five fixed API models, 56 rows, mean prediction, input checks; max difference={error:.3g}')
