# -*- coding: utf-8 -*-
"""
AMGN + HGF hybrid model prediction entry point.
Supports single-model prediction and multi-fold ensemble prediction.
"""

import os
import re
import glob
import argparse
import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from models import UltimateHybridModel
from data_utils import get_cached_graphs_or_process
from train_utils import get_gnn_predictions_inference, save_predictions_inference_to_csv


def discover_checkpoints(checkpoint_dir, folds='all'):
    """
    Automatically discover fold model weights in a directory.

    Returns:
        List of (fold_number, checkpoint_path) tuples sorted by fold number.
    """
    pattern = os.path.join(checkpoint_dir, '*_model_fold_*.pth')
    paths = glob.glob(pattern)
    checkpoints = []
    for p in paths:
        m = re.search(r'fold_(\d+)\.pth$', p)
        if m:
            checkpoints.append((int(m.group(1)), p))
    checkpoints.sort()

    if folds != 'all':
        fold_set = set(int(f.strip()) for f in folds.split(','))
        checkpoints = [(f, p) for f, p in checkpoints if f in fold_set]

    return checkpoints


def predict_single(checkpoint_path, loader, device):
    """Run inference with a single checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint['model_state_dict']
    mean_val = checkpoint['mean']
    std_val = checkpoint['std']
    node_in, edge_in, global_in = checkpoint['dims']

    model = UltimateHybridModel(node_in, edge_in, global_in).to(device)
    model.load_state_dict(state_dict)

    preds, smiles_list = get_gnn_predictions_inference(loader, model, device, mean_val, std_val)
    return smiles_list, preds


def predict_ensemble(checkpoints, loader, device):
    """Run ensemble inference with multiple fold models, returning mean and standard deviation."""
    all_fold_preds = []
    smiles_list = None

    for fold_num, ckpt_path in checkpoints:
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
        state_dict = checkpoint['model_state_dict']
        mean_val = checkpoint['mean']
        std_val = checkpoint['std']
        node_in, edge_in, global_in = checkpoint['dims']

        model = UltimateHybridModel(node_in, edge_in, global_in).to(device)
        model.load_state_dict(state_dict)

        preds, smi = get_gnn_predictions_inference(loader, model, device, mean_val, std_val)
        all_fold_preds.append(preds)
        if smiles_list is None:
            smiles_list = smi

    all_fold_preds = np.stack(all_fold_preds, axis=0)  # (n_folds, n_samples)
    mean_pred = np.mean(all_fold_preds, axis=0)
    std_pred = np.std(all_fold_preds, axis=0)

    return smiles_list, mean_pred, std_pred


def main():
    parser = argparse.ArgumentParser(description='Predict RI using trained AMGN+HF model')
    parser.add_argument('--input_csv', required=True, help='Path to input CSV containing a SMILES column')
    parser.add_argument('--smiles_col', default='SMILES', help='Name of the SMILES column')
    parser.add_argument('--output_csv', default=None, help='Path to output CSV (default: input name + _predictions.csv)')
    parser.add_argument('--checkpoint', default=None, help='Path to a single model checkpoint (choose this or --checkpoint_dir)')
    parser.add_argument('--checkpoint_dir', default=None, help='Directory containing fold checkpoints for automatic ensemble')
    parser.add_argument('--folds', default='all', help='Folds to use: all or comma-separated list, e.g. 1,3,5')
    parser.add_argument('--device', default='auto', choices=['auto', 'cuda', 'cpu'], help='Compute device')
    parser.add_argument('--batch_size', type=int, default=64, help='Inference batch size')
    parser.add_argument('--cache_path', default=None, help='Path to graph cache (optional, speeds up repeated inference)')
    args = parser.parse_args()

    # Argument validation
    if args.checkpoint is None and args.checkpoint_dir is None:
        parser.error('Either --checkpoint or --checkpoint_dir must be specified')
    if args.checkpoint is not None and args.checkpoint_dir is not None:
        parser.error('--checkpoint and --checkpoint_dir cannot be used together')

    # Device selection
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f"[Device] Using device: {device}")

    # Load input data
    if not os.path.exists(args.input_csv):
        raise FileNotFoundError(f"Input file not found: {args.input_csv}")

    df = pd.read_csv(args.input_csv)
    if args.smiles_col not in df.columns:
        raise ValueError(f"Column '{args.smiles_col}' not found in input CSV. Available columns: {list(df.columns)}")

    # Normalize SMILES column name to 'SMILES' for compatibility with cache functions
    if args.smiles_col != 'SMILES':
        df = df.rename(columns={args.smiles_col: 'SMILES'})

    # Create a temporary RI column to reuse cache functions
    df['RI'] = 0.0

    # Process graph data
    cache_path = args.cache_path
    remove_tmp_cache = False
    if cache_path is None:
        base_name = os.path.splitext(os.path.basename(args.input_csv))[0]
        cache_path = os.path.join('./cache_predict', f'{base_name}_graphs.pt')
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        remove_tmp_cache = True  # Mark as temporary cache to be removed after inference

    graphs = get_cached_graphs_or_process(df, 'RI', cache_path)
    if len(graphs) == 0:
        raise ValueError("Input data could not be converted to valid molecular graphs. Please check the SMILES column.")

    if remove_tmp_cache and os.path.exists(cache_path):
        try:
            os.remove(cache_path)
        except Exception:
            pass

    loader = DataLoader(graphs, batch_size=args.batch_size, shuffle=False)

    # Inference
    if args.checkpoint is not None:
        print(f"[Predict] Using single model: {args.checkpoint}")
        smiles_list, preds = predict_single(args.checkpoint, loader, device)
        stds = None
    else:
        checkpoints = discover_checkpoints(args.checkpoint_dir, args.folds)
        if not checkpoints:
            raise ValueError(f"No matching fold checkpoints found in {args.checkpoint_dir}")
        print(f"[Predict] Using {len(checkpoints)} fold models for ensemble prediction: {[f for f, _ in checkpoints]}")
        smiles_list, preds, stds = predict_ensemble(checkpoints, loader, device)

    # Determine output path
    if args.output_csv is None:
        base, ext = os.path.splitext(args.input_csv)
        args.output_csv = f"{base}_predictions{ext}"

    # Save results
    save_predictions_inference_to_csv(smiles_list, preds, args.output_csv, stds=stds)


if __name__ == '__main__':
    main()
