"""Apply the paper's structure/label filters to a raw BigSolDB v2.2 CSV."""
import argparse
import csv
import math
from pathlib import Path
from rdkit import Chem
METALS=({3,4,11,12,13}|set(range(19,32))|set(range(37,51))|set(range(55,85))|set(range(87,117)))
def structure(s):
    m=Chem.MolFromSmiles(s.strip())
    if m is None or not m.GetNumAtoms() or len(Chem.GetMolFrags(m))!=1:return None
    if any(a.GetAtomicNum()==0 or a.GetAtomicNum() in METALS for a in m.GetAtoms()):return None
    return Chem.MolToSmiles(m,isomericSmiles=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    with a.input.open(encoding='utf-8-sig',newline='') as f:r=csv.DictReader(f);fields=r.fieldnames;rows=list(r)
    if 'SMILES_Solute_canonical' in fields:raise ValueError('Provide the raw, not already cleaned, CSV')
    molecules={s:structure(s) for row in rows for s in [row['SMILES_Solute'],row['SMILES_Solvent']]}
    kept=[];seen=set()
    for row in rows:
        try:t,y=float(row['Temperature_K']),float(row['LogS(mol/L)'])
        except (ValueError,TypeError):continue
        if not math.isfinite(y) or not math.isfinite(t) or t<=0:continue
        solute,solvent=molecules[row['SMILES_Solute']],molecules[row['SMILES_Solvent']]
        key=tuple(row[f] for f in fields)
        if solute is None or solvent is None or key in seen:continue
        seen.add(key);kept.append({**row,'SMILES_Solute_canonical':solute,'SMILES_Solvent_canonical':solvent})
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields+['SMILES_Solute_canonical','SMILES_Solvent_canonical']);w.writeheader();w.writerows(kept)
    print(f'Raw records: {len(rows)}; retained: {len(kept)}; excluded: {len(rows)-len(kept)}')
