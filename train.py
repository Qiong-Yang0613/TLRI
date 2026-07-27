# -*- coding: utf-8 -*-
"""
AMGN + HGF hybrid model training entry point.
Supports:
  - Stage 1: SSNP base model pre-training on a single split
  - Stage 2 & 3: SNP / SP dataset transfer learning with 10-fold cross-validation
"""

import os
import copy
import gc
import argparse
import datetime
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from models import UltimateHybridModel
from data_utils import get_cached_graphs_or_process
from train_utils import (
    train_one_epoch, evaluate_mae, get_gnn_predictions, save_predictions_to_csv
)

# Environment config
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ==========================================
# 1. Stage 1: SSNP base model pre-training on a single split
# ==========================================
def run_ssnp_pretraining(args):
    print("\n" + "=" * 50)
    print("[Start] Stage 1: SSNP base model pre-training")
    print("=" * 50)

    if not os.path.exists(args.ssnp_csv):
        raise FileNotFoundError(f"SSNP pre-training dataset not found, please check the path: {args.ssnp_csv}")

    df_ssnp = pd.read_csv(args.ssnp_csv).dropna().reset_index(drop=True)

    train_val_df, test_df = train_test_split(df_ssnp, test_size=0.10, random_state=args.seed)
    train_df, val_df = train_test_split(train_val_df, test_size=0.111, random_state=args.seed)

    print(f"[Data] SSNP dataset split complete:")
    print(f"   Train: {len(train_df)} | Validation: {len(val_df)} | Hold-out test: {len(test_df)}")

    train_graphs = get_cached_graphs_or_process(train_df, 'RI', args.ssnp_train_cache)
    val_graphs = get_cached_graphs_or_process(val_df, 'RI', args.ssnp_val_cache)
    test_graphs = get_cached_graphs_or_process(test_df, 'RI', args.ssnp_test_cache)

    if len(train_graphs) == 0:
        raise ValueError("Graph conversion failed, no valid molecular features extracted.")

    train_ys = [g.y.item() for g in train_graphs]
    ssnp_mean, ssnp_std = np.mean(train_ys), np.std(train_ys)

    sample_g = train_graphs[0]
    NODE_IN = sample_g.x.shape[1]
    EDGE_IN = sample_g.edge_attr.shape[1]
    GLOBAL_IN = sample_g.global_feat.shape[1]

    train_loader = DataLoader(train_graphs, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_graphs, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_graphs, batch_size=args.batch_size, shuffle=False)

    model = UltimateHybridModel(NODE_IN, EDGE_IN, GLOBAL_IN).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.pretrain_lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.6, patience=10)
    criterion = nn.L1Loss()

    best_v_mae = float('inf')
    best_weights = None
    patience_counter = 0

    print(f"\n[Train] Starting SSNP pre-training...")
    for epoch in range(1, args.pretrain_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, ssnp_mean, ssnp_std)
        v_mae = evaluate_mae(model, val_loader, device, ssnp_mean, ssnp_std)
        scheduler.step(v_mae)

        if v_mae < best_v_mae:
            best_v_mae = v_mae
            best_weights = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch % 20 == 0:
            print(f"Epoch {epoch:3d} | Train Loss: {train_loss:.4f} | Val MAE: {v_mae:.2f}")

        if patience_counter >= args.pretrain_patience:
            print(f"   Early stopping at epoch {epoch}")
            break

    os.makedirs(args.pretrain_weight_dir, exist_ok=True)
    print(f"\n[Save] Saving best SSNP weights to: {args.pretrain_weight}")
    torch.save({
        'model_state_dict': best_weights,
        'mean': ssnp_mean,
        'std': ssnp_std,
        'dims': (NODE_IN, EDGE_IN, GLOBAL_IN)
    }, args.pretrain_weight)

    model.load_state_dict(best_weights)
    y_pred, y_true, smiles_list = get_gnn_predictions(test_loader, model, device, ssnp_mean, ssnp_std)
    print(f"\n[Result] SSNP test set performance: MAE: {mean_absolute_error(y_true, y_pred):.2f} | R2: {r2_score(y_true, y_pred):.4f}")

    ssnp_pred_csv = os.path.join(args.output_dir, 'ssnp_test_predictions.csv')
    save_predictions_to_csv(smiles_list, y_true, y_pred, ssnp_pred_csv)


# ==========================================
# 2. Generic transfer learning 10-fold cross-validation function
# ==========================================
def run_transfer_learning_cv(csv_path, save_dir, cache_path, dataset_name, args):
    """
    Generic 10-fold cross-validation training and fine-tuning controller.
    """
    print("\n" + "=" * 50)
    print(f"[Start] Stage: {dataset_name} transfer fine-tuning (10-fold CV)")
    print(f"   Output directory: {save_dir}")
    print("=" * 50)

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Target {dataset_name} dataset not found, please check the path: {csv_path}")

    df_target = pd.read_csv(csv_path).dropna().reset_index(drop=True)

    all_graphs = get_cached_graphs_or_process(df_target, 'RI', cache_path)
    if len(all_graphs) == 0:
        raise ValueError(f"{dataset_name} dataset graph conversion failed.")

    sample_g = all_graphs[0]
    NODE_IN = sample_g.x.shape[1]
    EDGE_IN = sample_g.edge_attr.shape[1]
    GLOBAL_IN = sample_g.global_feat.shape[1]

    GLOBAL_IN_FINAL = GLOBAL_IN
    state_dict_to_load = None

    if os.path.exists(args.pretrain_weight):
        print(f"[Load] Pre-trained SSNP weights found, parsing structure and adapting dimensions...")
        checkpoint = torch.load(args.pretrain_weight, map_location=device, weights_only=False)
        state_dict_to_load = checkpoint.get('model_state_dict', checkpoint)

        if 'global_proj.0.weight' in state_dict_to_load:
            GLOBAL_IN_FINAL = state_dict_to_load['global_proj.0.weight'].shape[1]
            print(f"[Result] Pre-trained feature input dimension mapped to {GLOBAL_IN_FINAL}")
    else:
        print(f"[Warning] Pre-trained weights not found, model will start training from scratch!")

    kf = KFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    cv_maes = []

    all_cv_smiles = []
    all_cv_true = []
    all_cv_pred = []
    all_cv_folds = []

    for fold, (train_val_idx, test_idx) in enumerate(kf.split(df_target)):
        print(f"\n[Fold] Starting fold {fold + 1} / {args.n_splits} fine-tuning...")

        # Further split train_val into 80% train and 10% validation
        train_idx, val_idx = train_test_split(train_val_idx, test_size=0.111, random_state=args.seed)

        train_graphs = [all_graphs[i] for i in train_idx]
        val_graphs = [all_graphs[i] for i in val_idx]
        test_graphs = [all_graphs[i] for i in test_idx]

        # Compute per-fold normalization statistics on the training set to prevent data leakage
        train_ys = [g.y.item() for g in train_graphs]
        t_mean = float(np.mean(train_ys))
        t_std = float(np.std(train_ys))

        train_loader = DataLoader(train_graphs, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_graphs, batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader(test_graphs, batch_size=args.batch_size, shuffle=False)

        model = UltimateHybridModel(NODE_IN, EDGE_IN, GLOBAL_IN_FINAL).to(device)

        if state_dict_to_load is not None:
            model.load_state_dict(state_dict_to_load, strict=False)
            init_lr = args.lr
        else:
            init_lr = args.pretrain_lr

        optimizer = torch.optim.AdamW(model.parameters(), lr=init_lr, weight_decay=5e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.6, patience=10)
        criterion = nn.L1Loss()

        best_v_mae = float('inf')
        best_weights = None
        patience_counter = 0

        for epoch in range(1, args.epochs + 1):
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, t_mean, t_std)
            v_mae = evaluate_mae(model, val_loader, device, t_mean, t_std)
            scheduler.step(v_mae)

            if v_mae < best_v_mae:
                best_v_mae = v_mae
                best_weights = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= args.patience:
                break

        # Save each fold's model weights
        fold_model_path = os.path.join(save_dir, f'{dataset_name.lower()}_model_fold_{fold + 1}.pth')
        torch.save({
            'model_state_dict': best_weights,
            'mean': t_mean,
            'std': t_std,
            'dims': (NODE_IN, EDGE_IN, GLOBAL_IN_FINAL)
        }, fold_model_path)

        # Evaluate fold model on the test split
        model.load_state_dict(best_weights)
        y_pred, y_true, smiles_list = get_gnn_predictions(test_loader, model, device, t_mean, t_std)
        fold_mae = mean_absolute_error(y_true, y_pred)
        fold_r2 = r2_score(y_true, y_pred)

        print(f"[Performance] Fold {fold + 1} fine-tuning performance - MAE: {fold_mae:.2f} | R2: {fold_r2:.4f}")
        cv_maes.append(fold_mae)

        # Export single-fold results
        fold_csv_path = os.path.join(save_dir, f'{dataset_name.lower()}_fold_{fold + 1}_test_predictions.csv')
        save_predictions_to_csv(smiles_list, y_true, y_pred, fold_csv_path)

        all_cv_smiles.extend(smiles_list)
        all_cv_true.extend(y_true)
        all_cv_pred.extend(y_pred)
        all_cv_folds.extend([fold + 1] * len(smiles_list))

    # Save aggregated predictions across all folds for this dataset
    df_all_cv = pd.DataFrame({
        'SMILES': all_cv_smiles,
        'True_RI': all_cv_true,
        'Predicted_RI': all_cv_pred,
        'Fold_Index': all_cv_folds,
        'Absolute_Error': np.abs(np.array(all_cv_true) - np.array(all_cv_pred))
    })
    summary_csv_path = os.path.join(save_dir, f'{dataset_name.lower()}_test_predictions.csv')
    df_all_cv.to_csv(summary_csv_path, index=False, encoding='utf-8-sig')
    print(f"\n[File] Aggregated {dataset_name} 10-fold CV predictions saved to: {summary_csv_path}")

    print(f"\n[Result] {dataset_name} fine-tuning 10-fold CV average performance:")
    print(f"   Mean MAE: {np.mean(cv_maes):.2f} +- {np.std(cv_maes):.2f}")


# ==========================================
# 3. Main entry point
# ==========================================
def main():
    parser = argparse.ArgumentParser(description='Train AMGN+HF hybrid model with 10-fold CV')

    # Data paths
    parser.add_argument('--ssnp_csv', default='./data/process_ssnp/SSNP_merged_output.csv', help='SSNP pre-training dataset path')
    parser.add_argument('--snp_csv', default='./data/process_snp/SNP_merged_output.csv', help='SNP dataset path')
    parser.add_argument('--sp_csv', default='./data/process_sp/SP_merged_output.csv', help='SP dataset path')

    # Pre-trained weight paths
    parser.add_argument('--pretrain_weight_dir', default='./results/SSNP/seed2model_new/', help='Pre-trained weight save directory')
    parser.add_argument('--pretrain_weight', default=None, help='Pre-trained weight file path (derived from pretrain_weight_dir by default)')

    # Cache paths
    parser.add_argument('--ssnp_cache_dir', default='./results/SSNP/cache_seed2_2/', help='SSNP cache directory')
    parser.add_argument('--snp_cache_dir', default='./results/SNP/cache_seed2/', help='SNP cache directory')
    parser.add_argument('--sp_cache_dir', default='./results/SP/cache_seed2/', help='SP cache directory')

    # Output path
    parser.add_argument('--output_dir', default=None, help='Run output root directory (auto-generated timestamp by default)')

    # Training control
    parser.add_argument('--dataset', default='SP', choices=['SNP', 'SP', 'BOTH'], help='Target dataset: SNP / SP / BOTH')
    parser.add_argument('--run_pretrain', action='store_true', help='Whether to run SSNP pre-training')
    parser.add_argument('--n_splits', type=int, default=10, help='Number of CV folds')
    parser.add_argument('--epochs', type=int, default=301, help='Max epochs per fold')
    parser.add_argument('--patience', type=int, default=35, help='Early stopping patience')
    parser.add_argument('--pretrain_epochs', type=int, default=201, help='Max pre-training epochs')
    parser.add_argument('--pretrain_patience', type=int, default=30, help='Pre-training early stopping patience')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.0001, help='Transfer learning learning rate')
    parser.add_argument('--pretrain_lr', type=float, default=0.0005, help='Pre-training learning rate')
    parser.add_argument('--seed', type=int, default=2, help='Random seed')

    args = parser.parse_args()

    # Set random seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Derive pre-trained weight path
    if args.pretrain_weight is None:
        args.pretrain_weight = os.path.join(args.pretrain_weight_dir, 'best_gnn_model.pt')

    # Derive cache file paths
    args.ssnp_train_cache = os.path.join(args.ssnp_cache_dir, 'ssnp_train_graphs.pt')
    args.ssnp_val_cache = os.path.join(args.ssnp_cache_dir, 'ssnp_val_graphs.pt')
    args.ssnp_test_cache = os.path.join(args.ssnp_cache_dir, 'ssnp_test_graphs.pt')
    args.snp_cache = os.path.join(args.snp_cache_dir, 'snp_full_graphs.pt')
    args.sp_cache = os.path.join(args.sp_cache_dir, 'sp_full_graphs.pt')

    # Create output directories
    if args.output_dir is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output_dir = f'./results/run_{timestamp}'

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.ssnp_cache_dir, exist_ok=True)
    os.makedirs(args.snp_cache_dir, exist_ok=True)
    os.makedirs(args.sp_cache_dir, exist_ok=True)

    print(f"[Device] Using device: {device}")
    print(f"[Directory] Run output directory: {args.output_dir}")

    # Pre-training
    if args.run_pretrain:
        run_ssnp_pretraining(args)
        gc.collect()
        torch.cuda.empty_cache()

    # Transfer learning
    if args.dataset in ('SNP', 'BOTH'):
        save_dir_snp = os.path.join(args.output_dir, 'SNP')
        os.makedirs(save_dir_snp, exist_ok=True)
        run_transfer_learning_cv(args.snp_csv, save_dir_snp, args.snp_cache, 'SNP', args)

    if args.dataset in ('SP', 'BOTH'):
        save_dir_sp = os.path.join(args.output_dir, 'SP')
        os.makedirs(save_dir_sp, exist_ok=True)
        run_transfer_learning_cv(args.sp_csv, save_dir_sp, args.sp_cache, 'SP', args)

    print(f"\n[Complete] Experiment finished. All outputs (models and test predictions) are saved in:\n[Directory] {args.output_dir}")


if __name__ == '__main__':
    main()
