"""RDKit-only chemistry utilities, also usable in the ML baseline environment."""
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
FP_PARAMS = dict(radius=2, fpSize=2048, includeChirality=True, useBondTypes=True,
                 countSimulation=False, includeRingMembership=True)

def canonical(smiles):
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError('SMILES must be a nonempty string')
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None or not mol.GetNumAtoms():
        raise ValueError('Invalid SMILES: ' + repr(smiles))
    return Chem.MolToSmiles(mol, isomericSmiles=True)

def fingerprints(smiles):
    gen = rdFingerprintGenerator.GetMorganGenerator(**FP_PARAMS)
    return np.stack([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(canonical(s))) for s in smiles]).astype(np.uint8)
