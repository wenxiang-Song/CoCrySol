"""Export native AFP readout attention for both molecules after interaction."""
import argparse
from pathlib import Path
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--device',default='cpu');p.add_argument('--rows',default='0',help='Zero-based row indices, e.g. 0,1,2')
    p.add_argument('--fusion-python');p.add_argument('--fusion-source',type=Path);p.add_argument('--cache-dir',type=Path)
    a=p.parse_args()
    import numpy as np
    import pandas as pd
    import torch
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D
    from matplotlib import colormaps
    from cocrysol.inference import validate_inputs,predict_frame
    from cocrysol.fusion_cycle import monomer_predictions
    torch.set_num_threads(4)
    raw=pd.read_csv(a.input);indices=[int(v) for v in a.rows.split(',')]
    if len(set(indices))!=len(indices) or any(i<0 or i>=len(raw) for i in indices):p.error('Rows must be unique in-range indices')
    data=validate_inputs(raw.iloc[indices].reset_index(drop=True))
    monomer=monomer_predictions(data,a.fusion_python,a.fusion_source,a.cache_dir,a.device)
    pred,maps=predict_frame(data,monomer,device=a.device,attention=True)
    a.output_dir.mkdir(parents=True,exist_ok=True);records=[]
    for i,original_row in enumerate(indices):
        for role in ['A','B']:
            mol=Chem.MolFromSmiles(data.loc[i,role+'_SMILES'])
            weights=np.mean(np.stack([maps[f][i][role] for f in range(5)]),axis=0)
            assert len(weights)==mol.GetNumAtoms()
            if np.ptp(weights)>0:relative=(weights-weights.min())/np.ptp(weights)
            else:relative=np.full(len(weights),.5)
            colors={k:tuple(float(v) for v in colormaps['RdBu_r'](.15+.70*relative[k])[:3]) for k in range(len(weights))}
            drawer=rdMolDraw2D.MolDraw2DSVG(600,420);opts=drawer.drawOptions();opts.useBWAtomPalette()
            drawer.DrawMolecule(mol,highlightAtoms=list(colors),highlightAtomColors=colors,
                                highlightAtomRadii={k:.3 for k in colors})
            drawer.FinishDrawing();(a.output_dir/f'row_{original_row}_{role}.svg').write_text(drawer.GetDrawingText())
            for atom,value in enumerate(weights):
                records.append({'input_row':original_row,'role':role,'canonical_SMILES':data.loc[i,role+'_SMILES'],
                    'atom_index':atom,'element':mol.GetAtomWithIdx(atom).GetSymbol(),
                    'mean_native_readout_attention':float(value),'N_times_attention':float(value*len(weights)),
                    'within_molecule_color_value':float(relative[atom]),'CoCrySol_logS':float(pred[i].mean())})
    pd.DataFrame(records).to_csv(a.output_dir/'atom_attention.csv',index=False)
    print('Saved attention CSV and separate A/B molecular SVGs:',a.output_dir)
