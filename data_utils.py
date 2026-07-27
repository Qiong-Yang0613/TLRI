# -*- coding: utf-8 -*-
"""
Chemical feature engine and graph data caching module.
"""

import os
import numpy as np
import torch
from torch_geometric.data import Data
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Fragments
from rdkit.ML.Descriptors import MoleculeDescriptors
from rdkit import RDLogger

# Environment config
RDLogger.DisableLog('rdApp.*')

base_desc_names = [d[0] for d in Descriptors._descList]
base_calc = MoleculeDescriptors.MolecularDescriptorCalculator(base_desc_names)
frag_funcs = [func_name for func_name in dir(Fragments) if func_name.startswith('fr_')]


# ==========================================
# 1. Chemical feature engine (with hydrogen completion)
# ==========================================
def get_ultra_global_feat(mol):
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 3, nBits=2048)
    fp_arr = np.zeros((2048,), dtype=np.float32)
    Chem.DataStructs.ConvertToNumpyArray(fp, fp_arr)
    base_feats = list(base_calc.CalcDescriptors(mol))
    base_feats = np.nan_to_num(np.array(base_feats, dtype=np.float32), nan=0.0)
    base_feats = np.clip(base_feats, -1e6, 1e6)
    frag_feats = [float(getattr(Fragments, f_name)(mol)) for f_name in frag_funcs]
    return np.concatenate([fp_arr, base_feats, frag_feats])


def atom_to_feature(atom, mol):
    try:
        chg = float(atom.GetProp('_GasteigerCharge'))
        if np.isnan(chg) or np.isinf(chg): chg = 0.0
    except: chg = 0.0
    syms = ['As', 'B', 'Br', 'C', 'Cl', 'F', 'Fe', 'Ge', 'H', 'Hg', 'I', 'N', 'Ni', 'O', 'P', 'S', 'Se', 'Si', 'Sn', 'V', 'Zn']
    sym_feat = [float(atom.GetSymbol() == s) for s in syms]
    return sym_feat + [atom.GetAtomicNum() / 100.0, atom.GetDegree() / 6.0, atom.GetTotalNumHs() / 4.0, float(atom.GetIsAromatic()), float(atom.IsInRing()), chg]


def smiles_to_graph(smiles, y_raw):
    """
    Convert a SMILES string into a PyG Data object.

    Args:
        smiles: SMILES string.
        y_raw: Target RI value (use a placeholder during inference).

    Returns:
        A torch_geometric.data.Data object, or None on failure.
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None: return None
        mol = Chem.AddHs(mol)
        AllChem.ComputeGasteigerCharges(mol)
        x = torch.tensor([atom_to_feature(a, mol) for a in mol.GetAtoms()], dtype=torch.float)
        edge_indices, edge_attrs = [], []
        for b in mol.GetBonds():
            f = [float(b.GetBondTypeAsDouble()), float(b.GetIsConjugated()), float(b.IsInRing())]
            edge_indices += [[b.GetBeginAtomIdx(), b.GetEndAtomIdx()], [b.GetEndAtomIdx(), b.GetBeginAtomIdx()]]
            edge_attrs += [f, f]
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
        g_feat = get_ultra_global_feat(mol)
        y = torch.tensor([y_raw], dtype=torch.float)
        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y,
                    global_feat=torch.tensor(g_feat, dtype=torch.float).unsqueeze(0), smiles=smiles)
    except: return None


def smiles_to_graph_inference(smiles):
    """Convert a single SMILES without a real RI label (used during inference)."""
    return smiles_to_graph(smiles, 0.0)


# ==========================================
# 2. Local persistent cache and loader
# ==========================================
def get_cached_graphs_or_process(df, ri_column, cache_path):
    """
    Adaptive cached graph reader: load from local cache if it exists,
    otherwise parse features and write the cache.

    Args:
        df: pandas DataFrame containing SMILES and RI columns.
        ri_column: Name of the RI column.
        cache_path: Path to the cache file.

    Returns:
        List of Data objects.
    """
    if os.path.exists(cache_path):
        print(f"[Cache] Found local cached graph data, loading: {cache_path}")
        try:
            data_list = torch.load(cache_path, weights_only=False)
            print(f"   Successfully loaded {len(data_list)} molecular graphs.")
            return data_list
        except Exception as e:
            print(f"[Warning] Cache read failed (error: {e}), restarting data conversion...")

    print(f"[Process] Converting {len(df)} SMILES entries into graphs...")
    data_list = []
    for idx, row in df.iterrows():
        g = smiles_to_graph(row['SMILES'], row[ri_column])
        if g is not None:
            data_list.append(g)

    try:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        torch.save(data_list, cache_path)
        print(f"[Save] Feature extraction complete, graph data saved to: {cache_path}")
    except Exception as e:
        print(f"[Warning] Cache write failed: {e}")

    return data_list
