#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Batch RI predictor for SSNP / SNP / SP models.

This script loads 10-fold checkpoints from model directories and predicts RI
values for SMILES in a CSV file. It keeps the original columns and appends
prediction columns such as `Pred_SSNP`, `Pred_SNP`, and `Pred_SP`.

Usage:
    D:\anaconda\envs\ri\python.exe ri_predictor.py ^
        --input "extral test set 500.csv" ^
        --output "ri_predictions.csv"
"""

from __future__ import annotations

import argparse
import glob
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, Fragments
from rdkit.ML.Descriptors import MoleculeDescriptors
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax

try:
    from torch_scatter import scatter
except ImportError:  # pragma: no cover
    from torch_geometric.utils import scatter


RDLogger.DisableLog("rdApp.*")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Feature engineering copied from the training script to keep inference aligned.
BASE_DESC_NAMES = [d[0] for d in Descriptors._descList]
BASE_CALC = MoleculeDescriptors.MolecularDescriptorCalculator(BASE_DESC_NAMES)
FRAG_FUNCS = [func_name for func_name in dir(Fragments) if func_name.startswith("fr_")]


def get_ultra_global_feat(mol: Chem.Mol) -> np.ndarray:
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 3, nBits=2048)
    fp_arr = np.zeros((2048,), dtype=np.float32)
    Chem.DataStructs.ConvertToNumpyArray(fp, fp_arr)
    base_feats = list(BASE_CALC.CalcDescriptors(mol))
    base_feats = np.nan_to_num(np.array(base_feats, dtype=np.float32), nan=0.0)
    base_feats = np.clip(base_feats, -1e6, 1e6)
    frag_feats = [float(getattr(Fragments, f_name)(mol)) for f_name in FRAG_FUNCS]
    return np.concatenate([fp_arr, base_feats, frag_feats]).astype(np.float32)


def atom_to_feature(atom: Chem.Atom, mol: Chem.Mol) -> List[float]:
    try:
        chg = float(atom.GetProp("_GasteigerCharge"))
        if np.isnan(chg) or np.isinf(chg):
            chg = 0.0
    except Exception:
        chg = 0.0

    syms = [
        "As", "B", "Br", "C", "Cl", "F", "Fe", "Ge", "H", "Hg", "I",
        "N", "Ni", "O", "P", "S", "Se", "Si", "Sn", "V", "Zn",
    ]
    sym_feat = [float(atom.GetSymbol() == s) for s in syms]
    return sym_feat + [
        atom.GetAtomicNum() / 100.0,
        atom.GetDegree() / 6.0,
        atom.GetTotalNumHs() / 4.0,
        float(atom.GetIsAromatic()),
        float(atom.IsInRing()),
        chg,
    ]


def smiles_to_graph(smiles: str) -> Optional[Data]:
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        mol = Chem.AddHs(mol)
        AllChem.ComputeGasteigerCharges(mol)

        x = torch.tensor([atom_to_feature(a, mol) for a in mol.GetAtoms()], dtype=torch.float)
        edge_indices: List[List[int]] = []
        edge_attrs: List[List[float]] = []
        for bond in mol.GetBonds():
            feat = [
                float(bond.GetBondTypeAsDouble()),
                float(bond.GetIsConjugated()),
                float(bond.IsInRing()),
            ]
            edge_indices += [
                [bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()],
                [bond.GetEndAtomIdx(), bond.GetBeginAtomIdx()],
            ]
            edge_attrs += [feat, feat]

        if len(edge_indices) == 0:
            return None

        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
        g_feat = torch.tensor(get_ultra_global_feat(mol), dtype=torch.float).unsqueeze(0)

        return Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            global_feat=g_feat,
        )
    except Exception:
        return None


class MolecularAttentionConv(MessagePassing):
    def __init__(self, in_channels: int, out_channels: int, edge_channels: int):
        super().__init__(aggr="add", node_dim=0)
        self.lin_src = nn.Linear(in_channels, out_channels)
        self.lin_dst = nn.Linear(in_channels, out_channels)
        self.lin_edge = nn.Linear(edge_channels, out_channels)
        self.att = nn.Parameter(torch.Tensor(1, out_channels))
        nn.init.xavier_uniform_(self.att)

    def forward(self, x, edge_index, edge_attr):
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_i, x_j, edge_attr, index, ptr, size_i):
        h_j = self.lin_src(x_j)
        h_i = self.lin_dst(x_i)
        h_e = self.lin_edge(edge_attr)
        alpha = torch.tanh(h_i + h_j + h_e)
        alpha = (alpha * self.att).sum(dim=-1)
        alpha = softmax(alpha, index, ptr, num_nodes=size_i)
        return alpha.unsqueeze(-1) * h_j


class CustomAttentiveGNNBackbone(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        edge_channels: int,
        num_layers: int = 4,
        num_timesteps: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.num_timesteps = num_timesteps
        self.node_init = nn.Sequential(nn.Linear(in_channels, hidden_channels), nn.SiLU())
        self.convs = nn.ModuleList()
        self.grus = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(MolecularAttentionConv(hidden_channels, hidden_channels, edge_channels))
            self.grus.append(nn.GRUCell(hidden_channels, hidden_channels))
        self.pool_gru = nn.GRUCell(hidden_channels, hidden_channels)
        self.pool_attn = nn.Sequential(nn.Linear(hidden_channels * 2, 1), nn.Sigmoid())
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr, batch):
        h = self.dropout(self.node_init(x))
        for idx in range(self.num_layers):
            msg = self.convs[idx](h, edge_index, edge_attr)
            msg = self.dropout(msg)
            h = self.grus[idx](msg, h)

        g_emb = scatter(h, batch, dim=0, reduce="sum")
        for _ in range(self.num_timesteps):
            g_broadcast = g_emb[batch]
            combined = torch.cat([h, g_broadcast], dim=-1)
            attn_weights = self.pool_attn(combined)
            attn_weights = softmax(attn_weights, batch, num_nodes=g_emb.size(0))
            aggregated_msg = scatter(h * attn_weights, batch, dim=0, reduce="sum")
            g_emb = self.pool_gru(aggregated_msg, g_emb)
        return g_emb


class HighwayGatedFusion(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.tradeoff = nn.Parameter(torch.zeros(1))
        self.gate_g = nn.Linear(dim, dim)
        self.gate_f = nn.Linear(dim, dim)
        self.interact_proj = nn.Sequential(
            nn.Linear(dim * 2, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.SiLU(),
            nn.Dropout(0.1),
        )

    def forward(self, g_emb, f_emb):
        raw_concat = torch.cat([g_emb, f_emb], dim=-1)
        g_gate = torch.sigmoid(self.gate_f(f_emb))
        f_gate = torch.sigmoid(self.gate_g(g_emb))
        g_gated = g_emb * g_gate
        f_gated = f_emb * f_gate
        gated_concat = torch.cat([g_gated, f_gated], dim=-1)
        gated_proj = self.interact_proj(gated_concat)
        return raw_concat + torch.tanh(self.tradeoff) * gated_proj


class UltimateHybridModel(nn.Module):
    def __init__(self, node_in: int, edge_in: int, global_in: int):
        super().__init__()
        self.global_in_dim = global_in
        self.gnn = CustomAttentiveGNNBackbone(node_in, 320, edge_in, num_layers=4, num_timesteps=3, dropout=0.1)
        self.global_proj = nn.Sequential(
            nn.Linear(self.global_in_dim, 1024),
            nn.LayerNorm(1024),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(1024, 320),
            nn.SiLU(),
        )
        self.fusion = HighwayGatedFusion(dim=320)
        self.head = nn.Sequential(
            nn.Linear(640, 512),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 1),
        )

    def forward(self, x, edge_index, edge_attr, batch, g_feat):
        if g_feat.shape[1] > self.global_in_dim:
            g_feat = g_feat[:, : self.global_in_dim]
        elif g_feat.shape[1] < self.global_in_dim:
            padding = torch.zeros(
                g_feat.shape[0],
                self.global_in_dim - g_feat.shape[1],
                dtype=g_feat.dtype,
                device=g_feat.device,
            )
            g_feat = torch.cat([g_feat, padding], dim=1)

        g_emb = self.gnn(x, edge_index, edge_attr, batch)
        f_emb = self.global_proj(g_feat)
        combined = self.fusion(g_emb, f_emb)
        return self.head(combined), combined


@dataclass
class ModelBundle:
    name: str
    checkpoints: List[str]


def discover_checkpoints(model_dir: str) -> List[str]:
    patterns = [
        os.path.join(model_dir, "*_fold_*.pth"),
        os.path.join(model_dir, "*.pth"),
        os.path.join(model_dir, "*.pt"),
    ]
    found: List[str] = []
    for pattern in patterns:
        found.extend(glob.glob(pattern))
    found = sorted(set(found))
    return found


def load_checkpoint(path: str) -> Dict:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Unsupported checkpoint format: {path}")
    if "model_state_dict" in ckpt:
        return ckpt
    return {
        "model_state_dict": ckpt,
        "mean": None,
        "std": None,
        "dims": None,
    }


def build_model_from_checkpoint(ckpt: Dict) -> Tuple[UltimateHybridModel, float, float]:
    dims = ckpt.get("dims")
    if not dims or len(dims) != 3:
        raise ValueError("Checkpoint missing `dims`.")
    node_in, edge_in, global_in = dims
    model = UltimateHybridModel(int(node_in), int(edge_in), int(global_in)).to(device)
    state_dict = ckpt["model_state_dict"]
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    mean = float(ckpt.get("mean", 0.0))
    std = float(ckpt.get("std", 1.0))
    if std == 0:
        std = 1.0
    return model, mean, std


def predict_with_ensemble(graphs: Sequence[Data], checkpoint_paths: Sequence[str], batch_size: int = 64) -> np.ndarray:
    if not graphs:
        return np.array([], dtype=np.float32)
    loader = DataLoader(list(graphs), batch_size=batch_size, shuffle=False)

    ensemble_preds: List[np.ndarray] = []
    for path in checkpoint_paths:
        ckpt = load_checkpoint(path)
        model, mean, std = build_model_from_checkpoint(ckpt)
        fold_preds: List[np.ndarray] = []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                pred, _ = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.global_feat)
                fold_preds.append((pred.view(-1).detach().cpu().numpy() * std) + mean)
        ensemble_preds.append(np.concatenate(fold_preds).astype(np.float32))

    return np.mean(np.stack(ensemble_preds, axis=0), axis=0)


def prepare_graphs(df: pd.DataFrame, smiles_col: str = "SMILES") -> Tuple[List[Data], List[int]]:
    graphs: List[Data] = []
    valid_indices: List[int] = []
    for idx, smi in enumerate(df[smiles_col].astype(str).tolist()):
        graph = smiles_to_graph(smi)
        if graph is None:
            continue
        graphs.append(graph)
        valid_indices.append(idx)
    return graphs, valid_indices


def append_predictions(
    df: pd.DataFrame,
    pred_col: str,
    preds: np.ndarray,
    valid_indices: Sequence[int],
) -> pd.DataFrame:
    out = df.copy()
    out[pred_col] = np.nan
    for idx, pred in zip(valid_indices, preds.tolist()):
        out.at[idx, pred_col] = float(pred)
    return out


def predict_single_smiles(
    smiles: str,
    model_dirs: Dict[str, str],
    batch_size: int = 1,
) -> pd.DataFrame:
    df = pd.DataFrame({"SMILES": [smiles]})
    return predict_dataframe(df, model_dirs=model_dirs, batch_size=batch_size, smiles_col="SMILES")


def predict_dataframe(
    df: pd.DataFrame,
    model_dirs: Dict[str, str],
    batch_size: int = 64,
    smiles_col: str = "SMILES",
    log_fn=None,
) -> pd.DataFrame:
    out = df.copy()
    graphs, valid_indices = prepare_graphs(out, smiles_col=smiles_col)
    for label, model_dir in model_dirs.items():
        checkpoints = discover_checkpoints(model_dir)
        if not checkpoints:
            message = f"[WARN] No checkpoints found for {label}: {model_dir}"
            (log_fn or print)(message)
            out[f"Pred_{label}"] = np.nan
            continue

        if not graphs:
            message = f"[WARN] No valid SMILES found for {label}."
            (log_fn or print)(message)
            out[f"Pred_{label}"] = np.nan
            continue

        preds = predict_with_ensemble(graphs, checkpoints, batch_size=batch_size)
        out = append_predictions(out, f"Pred_{label}", preds, valid_indices)
        (log_fn or print)(f"[INFO] {label}: loaded {len(checkpoints)} checkpoints, predicted {len(preds)} molecules.")

    return out


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Batch RI predictor for SSNP/SNP/SP models.")
    parser.add_argument("--input", required=True, help="Input CSV path containing SMILES.")
    parser.add_argument("--output", required=True, help="Output CSV path.")
    parser.add_argument("--smiles-col", default="SMILES", help="SMILES column name. Default: SMILES")
    parser.add_argument("--batch-size", type=int, default=64, help="Inference batch size.")
    parser.add_argument("--ssnp-dir", default="SSNP_model", help="Checkpoint directory for SSNP.")
    parser.add_argument("--snp-dir", default="SNP_model", help="Checkpoint directory for SNP.")
    parser.add_argument("--sp-dir", default="SP_model", help="Checkpoint directory for SP.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    if not os.path.exists(args.input):
        raise FileNotFoundError(args.input)

    df = pd.read_csv(args.input)
    model_dirs = {
        "SSNP": args.ssnp_dir,
        "SNP": args.snp_dir,
        "SP": args.sp_dir,
    }

    result = predict_dataframe(
        df,
        model_dirs=model_dirs,
        batch_size=args.batch_size,
        smiles_col=args.smiles_col,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    result.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"[DONE] Saved predictions to: {args.output}")


if __name__ == "__main__":
    main()
